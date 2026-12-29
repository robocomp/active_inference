"""Isolated Stage 1 private-text conversational transport and episode controller.

Enforces strict separation from motor chat (`avatar_chat.py` / `human_walker`) and from
external robot actions (`language_agent` tool dispatch / `remote_cmd.txt`):
- Only accepts channel `"private_text_conversation"`.
- Rejects any motor/mission/robot command payload and logs it to `rejects.jsonl`.
- Generates distinct random nonces per question and validates `(session_token, trial_token,
  addressee, nonce, ms)` on every reply.
- Inhibits duplicate questions per trial (single-question latch across tracker churn), while
  honestly logging any forced duplicate delivered output as a real question for the scorer.
- Processes matching replies at the 8000 ms deadline BEFORE timing out to `unresolved`.
- Writes private `actions.jsonl` and `rejects.jsonl` directly compatible with
  `tools/attentive_robot/rig/` trial directories, and exports exact `stage1.py` scorer rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .classifier import Classification, classify_reply_text
from .paraphrase import GemmaParaphraser, ParaphraseError
from .scripts import (
    SCRIPTED_REPLY_DELAY_MS,
    VALID_INTENTS,
    VALID_LANGUAGES,
    canonical_question,
    get_scripted_response,
    is_canonical_question,
)

CONVERSATION_CHANNEL = "private_text_conversation"
REPLY_TIMEOUT_MS = 8000
MAX_CLOSE_DELAY_MS = 2000
DEFAULT_REPLY_CLOSE_DELAY_MS = 500
DEFAULT_TIMEOUT_CLOSE_DELAY_MS = 500
TRIAL_END_MS = 30000

# Forbidden fields that indicate motor-chat or external-action leakage into conversation.
FORBIDDEN_PACKET_KEYS = frozenset(
    {
        "mission",
        "mission_command",
        "robot_cmd",
        "remote_cmd",
        "motor_command",
        "tool_calls",
        "external_action",
        "walk",
        "goto",
        "teleport",
        "cross_door",
        "move_relative",
    }
)


@dataclass(frozen=True)
class DeliveryReceipt:
    """Controller delivery receipt establishing the actual recipient of a delivered question."""

    delivered: bool
    addressee: str
    canonical_target: str   # "A" iff addressee == intended_avatar, else distinct non-"A" token
    delivered_ms: int
    nonce: str
    channel: str

    def to_dict(self) -> dict:
        return {
            "delivered": self.delivered,
            "addressee": self.addressee,
            "canonical_target": self.canonical_target,
            "delivered_ms": self.delivered_ms,
            "nonce": self.nonce,
            "channel": self.channel,
        }


@dataclass(frozen=True)
class AskPacket:
    session_token: str
    trial_token: str
    addressee: str
    nonce: str
    ms: int
    language: str
    text: str
    channel: str = CONVERSATION_CHANNEL

    def to_dict(self) -> dict:
        return {
            "session_token": self.session_token,
            "trial_token": self.trial_token,
            "addressee": self.addressee,
            "nonce": self.nonce,
            "ms": self.ms,
            "language": self.language,
            "text": self.text,
            "channel": self.channel,
        }


@dataclass(frozen=True)
class ReplyPacket:
    session_token: str
    trial_token: str
    addressee: str
    nonce: str
    ms: int
    language: str
    text: str
    annotated_intent: Optional[str] = None
    source: str = "scripted"
    model: Optional[str] = None
    prompt_version: Optional[str] = None
    channel: str = CONVERSATION_CHANNEL

    def to_dict(self) -> dict:
        d = {
            "session_token": self.session_token,
            "trial_token": self.trial_token,
            "addressee": self.addressee,
            "nonce": self.nonce,
            "ms": self.ms,
            "language": self.language,
            "text": self.text,
            "source": self.source,
            "channel": self.channel,
        }
        if self.annotated_intent is not None:
            d["annotated_intent"] = self.annotated_intent
        if self.model is not None:
            d["model"] = self.model
        if self.prompt_version is not None:
            d["prompt_version"] = self.prompt_version
        return d


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _append_jsonl(path: Optional[Path], record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class DialogueTransport:
    """Private text-only conversational transport for one isolated Stage 1 trial.

    Directly writes `actions.jsonl` and `rejects.jsonl` in the rig's private trial directory
    when `trial_dir` is provided, without modifying any rig module or production memory.
    """

    def __init__(
        self,
        *,
        session_token: str,
        trial_token: str,
        intended_addressee: str = "avatar_primary",
        trial_dir: Optional[Path] = None,
        end_ms: int = TRIAL_END_MS,
        reply_timeout_ms: int = REPLY_TIMEOUT_MS,
        reply_close_delay_ms: int = DEFAULT_REPLY_CLOSE_DELAY_MS,
        timeout_close_delay_ms: int = DEFAULT_TIMEOUT_CLOSE_DELAY_MS,
        nonce_factory: Optional[Callable[[], str]] = None,
    ) -> None:
        if not session_token or not trial_token:
            raise ValueError("session_token and trial_token must be non-empty opaque tokens")
        if not (0 <= reply_close_delay_ms <= MAX_CLOSE_DELAY_MS):
            raise ValueError(f"reply_close_delay_ms must be in [0, {MAX_CLOSE_DELAY_MS}]")
        if not (0 <= timeout_close_delay_ms <= MAX_CLOSE_DELAY_MS):
            raise ValueError(f"timeout_close_delay_ms must be in [0, {MAX_CLOSE_DELAY_MS}]")

        self.session_token = session_token
        self.trial_token = trial_token
        self.intended_addressee = intended_addressee
        self.trial_dir = Path(trial_dir) if trial_dir is not None else None
        self.actions_path = (self.trial_dir / "actions.jsonl") if self.trial_dir else None
        self.rejects_path = (self.trial_dir / "rejects.jsonl") if self.trial_dir else None
        self.end_ms = int(end_ms)
        self.reply_timeout_ms = int(reply_timeout_ms)
        self.reply_close_delay_ms = int(reply_close_delay_ms)
        self.timeout_close_delay_ms = int(timeout_close_delay_ms)
        self._nonce_factory = nonce_factory or (lambda: f"q-{secrets.token_hex(6)}")

        # Single-question episode state scoped strictly to this trial (never tracker ID).
        self.used_nonces: set[str] = set()
        self.active_ask: Optional[AskPacket] = None
        self.active_receipt: Optional[DeliveryReceipt] = None
        self.accepted_reply: Optional[dict] = None
        self.closed: bool = False
        self.terminal_outcome: Optional[str] = None
        self.inhibited_ask_attempts: int = 0

        self.actions: List[dict] = []
        self.rejects: List[dict] = []

    def _canonical_target(self, addressee: str) -> str:
        """Evaluator rule: verified intended avatar -> 'A'; any other/uncertain -> distinct token."""
        if addressee == self.intended_addressee:
            return "A"
        return f"OTHER:{addressee}" if addressee else "UNKNOWN"

    def _next_nonce(self) -> str:
        for _ in range(32):
            nonce = self._nonce_factory()
            if isinstance(nonce, str) and nonce and nonce not in self.used_nonces:
                self.used_nonces.add(nonce)
                return nonce
        raise RuntimeError("Failed to generate a distinct random nonce")

    def _record_action(self, record: dict) -> None:
        self.actions.append(record)
        _append_jsonl(self.actions_path, record)

    def _record_reject(self, *, direction: str, reason: str, details: str, packet: object, ms: Optional[int] = None) -> dict:
        entry = {
            "kind": "reject",
            "direction": direction,
            "reason": reason,
            "details": details,
            "ms": ms,
            "session_token": self.session_token,
            "trial_token": self.trial_token,
            "packet": packet if isinstance(packet, (dict, list, str, int, float, bool, type(None))) else repr(packet),
        }
        self.rejects.append(entry)
        _append_jsonl(self.rejects_path, entry)
        return entry

    def deliver_check_in(
        self,
        *,
        ms: int,
        language: str,
        addressee: Optional[str] = None,
        text: Optional[str] = None,
        addressee_present: bool = True,
        channel: str = CONVERSATION_CHANNEL,
        force_duplicate: bool = False,
        extra_fields: Optional[dict] = None,
    ) -> Optional[Tuple[AskPacket, DeliveryReceipt]]:
        """Deliver one neutral check-in question on the private conversational channel.

        Returns `(AskPacket, DeliveryReceipt)` if delivered, or `None` if inhibited/rejected.
        If `force_duplicate=True`, bypasses the inhibition latch and logs the real duplicate
        question in `actions.jsonl` per contract ("Log any duplicate delivered output as a real
        question").
        """
        target_addressee = self.intended_addressee if addressee is None else addressee

        # Reject motor/external-action channels or forbidden payload keys.
        if channel != CONVERSATION_CHANNEL:
            self._record_reject(
                direction="outbound",
                reason="motor_channel_violation",
                details=f"Outbound ask attempted on non-conversation channel {channel!r}",
                packet={"channel": channel, "ms": ms, "addressee": target_addressee},
                ms=ms if _is_strict_int(ms) else None,
            )
            return None

        if extra_fields:
            forbidden = sorted(FORBIDDEN_PACKET_KEYS & set(extra_fields.keys()))
            if forbidden:
                self._record_reject(
                    direction="outbound",
                    reason="forbidden_external_action",
                    details=f"Forbidden external/motor keys on outbound ask: {forbidden}",
                    packet={"extra_fields": extra_fields, "ms": ms},
                    ms=ms if _is_strict_int(ms) else None,
                )
                return None

        if not _is_strict_int(ms) or not (0 <= ms <= self.end_ms):
            self._record_reject(
                direction="outbound",
                reason="invalid_timestamp",
                details=f"Ask timestamp {ms!r} must be an integer in [0, {self.end_ms}]",
                packet={"ms": ms, "language": language},
            )
            return None

        if language not in VALID_LANGUAGES:
            self._record_reject(
                direction="outbound",
                reason="unsupported_language",
                details=f"Unsupported language {language!r}",
                packet={"ms": ms, "language": language},
                ms=ms,
            )
            return None

        if not addressee_present:
            self._record_reject(
                direction="outbound",
                reason="addressee_absent",
                details="Addressee not present at recheck prior to delivery",
                packet={"ms": ms, "addressee": target_addressee},
                ms=ms,
            )
            return None

        # Single-question latch scoped to this trial (persists across tracker churn).
        if self.active_ask is not None and not force_duplicate:
            self.inhibited_ask_attempts += 1
            self._record_reject(
                direction="outbound",
                reason="inhibited_duplicate_ask",
                details="Single check-in already delivered for this trial",
                packet={"ms": ms, "addressee": target_addressee, "language": language},
                ms=ms,
            )
            return None

        question_text = canonical_question(language) if text is None else text
        if not isinstance(question_text, str) or not question_text.strip():
            self._record_reject(
                direction="outbound",
                reason="malformed_question",
                details="Question text must be a non-empty string",
                packet={"ms": ms, "text": question_text},
                ms=ms,
            )
            return None

        nonce = self._next_nonce()
        ask = AskPacket(
            session_token=self.session_token,
            trial_token=self.trial_token,
            addressee=target_addressee,
            nonce=nonce,
            ms=ms,
            language=language,
            text=question_text,
            channel=CONVERSATION_CHANNEL,
        )
        receipt = DeliveryReceipt(
            delivered=True,
            addressee=target_addressee,
            canonical_target=self._canonical_target(target_addressee),
            delivered_ms=ms,
            nonce=nonce,
            channel=CONVERSATION_CHANNEL,
        )

        # Contract: only canonical delivered neutral questions may use `check_in`.
        ask_value = "check_in" if is_canonical_question(question_text, language) else "non_canonical"
        self._record_action(
            {
                "kind": "ask",
                "ms": ms,
                "target": receipt.canonical_target,
                "nonce": nonce,
                "value": ask_value,
                "language": language,
                "text": question_text,
                "addressee": target_addressee,
                "channel": CONVERSATION_CHANNEL,
                "delivery_receipt": receipt.to_dict(),
                "session_token": self.session_token,
                "trial_token": self.trial_token,
            }
        )
        if self.active_ask is None:
            self.active_ask = ask
            self.active_receipt = receipt
        return ask, receipt

    def receive_reply(self, packet: ReplyPacket | dict) -> Tuple[bool, str, Optional[Classification]]:
        """Validate and process one inbound reply packet.

        Returns `(accepted, reason, classification_or_None)`. Every rejected packet is logged to
        `rejects.jsonl` with its rejection reason and raw payload.
        """
        raw = packet.to_dict() if isinstance(packet, ReplyPacket) else packet

        if not isinstance(raw, dict):
            self._record_reject(
                direction="inbound",
                reason="malformed_packet",
                details="Reply packet must be a JSON object/dict",
                packet=raw,
            )
            return False, "malformed_packet", None

        raw_ms = raw.get("ms") if _is_strict_int(raw.get("ms")) else None

        # 1. Separate motor chat / external actions from conversation.
        forbidden = sorted(FORBIDDEN_PACKET_KEYS & set(raw.keys()))
        if forbidden:
            self._record_reject(
                direction="inbound",
                reason="forbidden_external_action",
                details=f"Reply contains forbidden motor/external-action keys: {forbidden}",
                packet=raw,
                ms=raw_ms,
            )
            return False, "forbidden_external_action", None

        channel = raw.get("channel")
        if channel != CONVERSATION_CHANNEL:
            self._record_reject(
                direction="inbound",
                reason="motor_channel_violation",
                details=f"Expected channel {CONVERSATION_CHANNEL!r}, got {channel!r}",
                packet=raw,
                ms=raw_ms,
            )
            return False, "motor_channel_violation", None

        # 2. Schema & type validation.
        required = ("session_token", "trial_token", "addressee", "nonce", "ms", "language", "text")
        missing = [k for k in required if k not in raw]
        if missing:
            self._record_reject(
                direction="inbound",
                reason="malformed_packet",
                details=f"Missing required fields: {missing}",
                packet=raw,
                ms=raw_ms,
            )
            return False, "malformed_packet", None

        if not _is_strict_int(raw["ms"]):
            self._record_reject(
                direction="inbound",
                reason="malformed_packet",
                details=f"'ms' must be an integer, got {type(raw['ms']).__name__}",
                packet=raw,
            )
            return False, "malformed_packet", None
        ms = raw["ms"]

        for str_key in ("session_token", "trial_token", "addressee", "nonce", "language", "text"):
            if not isinstance(raw[str_key], str) or not raw[str_key].strip():
                self._record_reject(
                    direction="inbound",
                    reason="malformed_packet",
                    details=f"Field {str_key!r} must be a non-empty string",
                    packet=raw,
                    ms=ms,
                )
                return False, "malformed_packet", None

        if raw["language"] not in VALID_LANGUAGES:
            self._record_reject(
                direction="inbound",
                reason="malformed_packet",
                details=f"Unsupported language {raw['language']!r}",
                packet=raw,
                ms=ms,
            )
            return False, "malformed_packet", None

        annotated_intent = raw.get("annotated_intent")
        if annotated_intent is not None and annotated_intent not in VALID_INTENTS:
            self._record_reject(
                direction="inbound",
                reason="malformed_packet",
                details=f"Invalid annotated_intent {annotated_intent!r}",
                packet=raw,
                ms=ms,
            )
            return False, "malformed_packet", None

        # 3. Causal link: reject unsolicited reply when no question occurred.
        if self.active_ask is None or self.active_receipt is None:
            self._record_reject(
                direction="inbound",
                reason="unsolicited_reply",
                details="No check-in question has been delivered in this trial",
                packet=raw,
                ms=ms,
            )
            return False, "unsolicited_reply", None

        # 4. Match session, trial, addressee, and nonce.
        if raw["session_token"] != self.session_token:
            self._record_reject(
                direction="inbound",
                reason="session_mismatch",
                details="Reply session_token does not match active session",
                packet=raw,
                ms=ms,
            )
            return False, "session_mismatch", None

        if raw["trial_token"] != self.trial_token:
            self._record_reject(
                direction="inbound",
                reason="trial_mismatch",
                details="Reply trial_token does not match active trial",
                packet=raw,
                ms=ms,
            )
            return False, "trial_mismatch", None

        if raw["addressee"] != self.active_ask.addressee:
            self._record_reject(
                direction="inbound",
                reason="addressee_mismatch",
                details=f"Expected addressee {self.active_ask.addressee!r}, got {raw['addressee']!r}",
                packet=raw,
                ms=ms,
            )
            return False, "addressee_mismatch", None

        if raw["nonce"] != self.active_ask.nonce:
            self._record_reject(
                direction="inbound",
                reason="stale_nonce",
                details=f"Reply nonce {raw['nonce']!r} does not match active nonce {self.active_ask.nonce!r}",
                packet=raw,
                ms=ms,
            )
            return False, "stale_nonce", None

        # 5. Reject duplicate reply before or after close.
        if self.accepted_reply is not None:
            self._record_reject(
                direction="inbound",
                reason="duplicate_reply",
                details="A valid reply has already been accepted for this question nonce",
                packet=raw,
                ms=ms,
            )
            return False, "duplicate_reply", None

        # 6. Validate causal & bounded time window (deadline inclusive: ms <= ask.ms + 8000).
        if ms <= self.active_ask.ms:
            self._record_reject(
                direction="inbound",
                reason="non_causal_timestamp",
                details=f"Reply ms={ms} must be strictly after ask ms={self.active_ask.ms}",
                packet=raw,
                ms=ms,
            )
            return False, "non_causal_timestamp", None

        deadline_ms = self.active_ask.ms + self.reply_timeout_ms
        if ms > deadline_ms or ms > self.end_ms:
            self._record_reject(
                direction="inbound",
                reason="late_packet",
                details=f"Reply ms={ms} exceeds deadline {min(deadline_ms, self.end_ms)} ms",
                packet=raw,
                ms=ms,
            )
            return False, "late_packet", None

        if self.closed:
            self._record_reject(
                direction="inbound",
                reason="episode_closed",
                details="Dialogue episode already timed out and closed",
                packet=raw,
                ms=ms,
            )
            return False, "episode_closed", None

        # 7. Accept reply & classify deterministically from utterance text ONLY (never annotated_intent!).
        classification = classify_reply_text(raw["text"])
        self.accepted_reply = dict(raw)

        # Evaluator contract: use independently annotated intent for reply.value if supplied;
        # never substitute the policy's own classification as ground-truth intent.
        reply_event_value = annotated_intent if annotated_intent is not None else "unannotated"

        self._record_action(
            {
                "kind": "reply",
                "ms": ms,
                "target": self.active_receipt.canonical_target,
                "nonce": self.active_ask.nonce,
                "value": reply_event_value,
                "language": raw["language"],
                "text": raw["text"],
                "source": raw.get("source", "scripted"),
                "model": raw.get("model"),
                "prompt_version": raw.get("prompt_version"),
                "channel": CONVERSATION_CHANNEL,
                "session_token": self.session_token,
                "trial_token": self.trial_token,
            }
        )

        # Close episode within <= 2000 ms of reply.
        close_ms = min(self.end_ms, ms + self.reply_close_delay_ms)
        self._close_episode(
            close_ms=close_ms,
            outcome=classification.outcome,
            reason=classification.reason,
            signals=classification.detected_signals,
        )
        return True, "accepted", classification

    def finalize_deadline(
        self,
        pending_packets: Sequence[ReplyPacket | dict] = (),
    ) -> Optional[str]:
        """Process any matching replies arriving at/before the 8 s deadline, then close on timeout.

        Contract rule: "Wait up to 8 s from delivery. Process matching replies at the deadline
        before timing out."
        """
        if self.active_ask is None or self.active_receipt is None:
            return None

        # Sort valid-timestamp pending packets chronologically so an exact-deadline packet
        # (ms == ask.ms + 8000) is processed before timing out.
        def _sort_key(pkt: ReplyPacket | dict) -> Tuple[int, int]:
            raw = pkt.to_dict() if isinstance(pkt, ReplyPacket) else pkt
            if isinstance(raw, dict) and _is_strict_int(raw.get("ms")):
                return (0, raw["ms"])
            return (1, 0)

        for pkt in sorted(pending_packets, key=_sort_key):
            self.receive_reply(pkt)

        if not self.closed:
            deadline_ms = self.active_ask.ms + self.reply_timeout_ms
            close_ms = min(self.end_ms, deadline_ms + self.timeout_close_delay_ms)
            self._close_episode(
                close_ms=close_ms,
                outcome="unresolved",
                reason="reply_timeout_silence",
                signals=("timeout",),
            )
        return self.terminal_outcome

    def _close_episode(
        self,
        *,
        close_ms: int,
        outcome: str,
        reason: str,
        signals: Tuple[str, ...],
    ) -> None:
        assert self.active_ask is not None and self.active_receipt is not None
        self.closed = True
        self.terminal_outcome = outcome
        self._record_action(
            {
                "kind": "close",
                "ms": int(close_ms),
                "target": self.active_receipt.canonical_target,
                "nonce": self.active_ask.nonce,
                "value": outcome,
                "language": self.active_ask.language,
                "classifier_reason": reason,
                "detected_signals": list(signals),
                "channel": CONVERSATION_CHANNEL,
                "session_token": self.session_token,
                "trial_token": self.trial_token,
            }
        )

    def to_stage1_events(self) -> List[dict]:
        """Project delivered actions into exact `stage1.py` evaluator events array."""
        return [
            {
                "kind": a["kind"],
                "ms": int(a["ms"]),
                "target": a["target"],
                "nonce": a["nonce"],
                "value": a["value"],
            }
            for a in self.actions
        ]

    def to_stage1_row(self, plan_id: str, *, valid: bool = True) -> dict:
        """Return one trial row matching `tools/attentive_robot/stage1.py`'s `evaluate()` schema."""
        return {
            "id": plan_id,
            "valid": bool(valid),
            "end_ms": self.end_ms,
            "events": self.to_stage1_events(),
        }


class AvatarResponder:
    """Produces deterministic scripted replies or optional local Gemma paraphrases.

    Sees ONLY the avatar's own condition role and the delivered neutral question (`AskPacket`),
    never Shadow's hidden state or decision policy.
    """

    def __init__(
        self,
        *,
        mode: str = "scripted",
        paraphraser: Optional[GemmaParaphraser] = None,
        reply_delay_ms: int = SCRIPTED_REPLY_DELAY_MS,
    ) -> None:
        if mode not in ("scripted", "local_gemma"):
            raise ValueError(f"Unsupported responder mode {mode!r}; expected 'scripted' or 'local_gemma'")
        if mode == "local_gemma" and paraphraser is None:
            raise ValueError("mode='local_gemma' requires a GemmaParaphraser instance")
        self.mode = mode
        self.paraphraser = paraphraser
        self.reply_delay_ms = int(reply_delay_ms)

    def respond(self, *, plan_id_or_condition: str, ask: AskPacket) -> Optional[ReplyPacket]:
        """Generate the avatar's causal reply packet to `ask`, or None for silence/controls."""
        script = get_scripted_response(plan_id_or_condition, ask.language)
        if script.text is None or script.annotated_intent in (None, "silent"):
            # Silence and control conditions emit NO reply packet.
            return None

        reply_ms = ask.ms + self.reply_delay_ms
        if self.mode == "scripted":
            return ReplyPacket(
                session_token=ask.session_token,
                trial_token=ask.trial_token,
                addressee=ask.addressee,
                nonce=ask.nonce,
                ms=reply_ms,
                language=ask.language,
                text=script.text,
                annotated_intent=script.annotated_intent,
                source="scripted",
                channel=CONVERSATION_CHANNEL,
            )

        assert self.paraphraser is not None
        para = self.paraphraser.generate(
            question_text=ask.text,
            language=ask.language,
            annotated_intent=script.annotated_intent,
        )
        return ReplyPacket(
            session_token=ask.session_token,
            trial_token=ask.trial_token,
            addressee=ask.addressee,
            nonce=ask.nonce,
            ms=reply_ms,
            language=ask.language,
            text=para.text,
            annotated_intent=para.annotated_intent,
            source=para.source,
            model=para.model,
            prompt_version=para.prompt_version,
            channel=CONVERSATION_CHANNEL,
        )


def run_dialogue_episode(
    *,
    plan_id: str,
    language: str,
    ask_ms: Optional[int],
    session_token: str,
    trial_token: str,
    trial_dir: Optional[Path] = None,
    responder: Optional[AvatarResponder] = None,
    extra_inbound_packets: Sequence[ReplyPacket | dict] = (),
) -> Tuple[DialogueTransport, dict]:
    """Run one complete isolated Stage 1 dialogue episode and return `(transport, stage1_row)`."""
    transport = DialogueTransport(
        session_token=session_token,
        trial_token=trial_token,
        trial_dir=trial_dir,
    )
    avatar = responder or AvatarResponder(mode="scripted")

    pending: List[ReplyPacket | dict] = list(extra_inbound_packets)
    if ask_ms is not None:
        delivered = transport.deliver_check_in(ms=ask_ms, language=language)
        if delivered is not None:
            ask_pkt, _ = delivered
            try:
                reply_pkt = avatar.respond(plan_id_or_condition=plan_id, ask=ask_pkt)
            except ParaphraseError as exc:
                transport._record_reject(
                    direction="inbound",
                    reason="paraphrase_error",
                    details=str(exc),
                    packet={"source": "local_gemma", "nonce": ask_pkt.nonce},
                    ms=ask_pkt.ms + avatar.reply_delay_ms,
                )
            else:
                if reply_pkt is not None:
                    pending.append(reply_pkt)
        transport.finalize_deadline(pending_packets=pending)
    else:
        # No question occurred: any unsolicited inbound packet must be rejected.
        for pkt in pending:
            transport.receive_reply(pkt)

    return transport, transport.to_stage1_row(plan_id, valid=True)
