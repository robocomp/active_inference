"""Comprehensive offline tests for Stage 1 isolated dialogue transport, scripts, and local Gemma."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.attentive_robot import stage1  # noqa: E402
from tools.attentive_robot.dialogue import (  # noqa: E402
    APPROVED_GEMMA_PHRASES,
    AvatarResponder,
    CANONICAL_QUESTIONS,
    CONVERSATION_CHANNEL,
    CloudDependencyForbiddenError,
    DialogueTransport,
    FakeGemmaBackend,
    GemmaParaphraser,
    INTENT_TO_OUTCOME,
    MalformedParaphraseError,
    PRIMARY_SCRIPTS,
    PROMPT_VERSION,
    ParaphraseConfig,
    ParaphraseTimeoutError,
    ReplyPacket,
    canonical_question,
    classify_reply_text,
    get_scripted_response,
    is_canonical_question,
    parse_ollama_paraphrase_response,
    run_dialogue_episode,
    validate_local_ollama_url,
)
from tools.attentive_robot.dialogue import cli as dialogue_cli  # noqa: E402
from tools.attentive_robot.rig import IsolatedSession, TrialRigAdapter  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class BilingualScriptsAndNegationTests(unittest.TestCase):
    def test_canonical_questions_en_and_es(self):
        self.assertEqual(canonical_question("en"), "Are you alright? Do you need help?")
        self.assertEqual(canonical_question("es"), "¿Estás bien? ¿Necesitas ayuda?")
        self.assertTrue(is_canonical_question(CANONICAL_QUESTIONS["en"], "en"))
        self.assertTrue(is_canonical_question(CANONICAL_QUESTIONS["es"], "es"))
        self.assertFalse(is_canonical_question("Did you fall down?", "en"))
        self.assertFalse(is_canonical_question(CANONICAL_QUESTIONS["en"], "es"))

    def test_all_16_approved_gemma_phrases_classified_accurately(self):
        self.assertEqual(len(APPROVED_GEMMA_PHRASES), 16)
        en_count = sum(1 for r in APPROVED_GEMMA_PHRASES if r["language"] == "en")
        es_count = sum(1 for r in APPROVED_GEMMA_PHRASES if r["language"] == "es")
        self.assertEqual((en_count, es_count), (8, 8))
        for row in APPROVED_GEMMA_PHRASES:
            res = classify_reply_text(row["text"])
            expected = INTENT_TO_OUTCOME[row["intent"]]
            self.assertEqual(
                res.outcome,
                expected,
                f"Misclassified {row!r}: got {res.outcome} ({res.reason}, {res.detected_signals})",
            )

    def test_all_primary_scripts_en_and_es(self):
        for cond, by_lang in PRIMARY_SCRIPTS.items():
            self.assertEqual(set(by_lang.keys()), {"en", "es"})
            for lang, script in by_lang.items():
                if cond == "side_silent":
                    self.assertIsNone(script.text)
                    self.assertEqual(script.annotated_intent, "silent")
                else:
                    self.assertIsNotNone(script.text)
                    res = classify_reply_text(script.text)
                    self.assertEqual(res.outcome, script.expected_outcome, f"{cond}/{lang}: {res}")

        for control in ("bed-0", "sofa-1", "seated-2", "bend-0", "brief-1", "empty-2"):
            for lang in ("en", "es"):
                sc = get_scripted_response(control, lang)
                self.assertIsNone(sc.text)
                self.assertIsNone(sc.annotated_intent)

    def test_negation_and_priority_rules_both_languages(self):
        # Negated help -> safe / resolved (never falsely triggers help)
        for text in (
            "I don't need help.",
            "I do not need any assistance.",
            "No, I'm okay.",
            "No necesito ayuda.",
            "No hace falta ayuda.",
            "No, estoy bien.",
        ):
            self.assertEqual(classify_reply_text(text).outcome, "resolved", text)

        # Negated reassurance + explicit help -> assistance_requested
        for text in (
            "I am not fine. Please help me.",
            "No, please help me.",
            "No estoy bien. Necesito ayuda.",
            "No, por favor ayúdame.",
        ):
            self.assertEqual(classify_reply_text(text).outcome, "assistance_requested", text)

        # Negated reassurance alone -> unresolved (never false reassurance!)
        for text in (
            "I am not fine.",
            "I'm not okay.",
            "No estoy bien.",
            "No me encuentro bien.",
            "Estoy mal.",
        ):
            self.assertEqual(classify_reply_text(text).outcome, "unresolved", text)

        # Clear help overrides generic reassurance or negated help in later clause
        for text in (
            "I'm fine, actually please help me.",
            "Estoy bien, pero llama a alguien.",
            "I don't need help, actually please help me.",
        ):
            self.assertEqual(classify_reply_text(text).outcome, "assistance_requested", text)

        # Uncertainty alongside reassurance or empty/gibberish -> unresolved
        for text in (
            "I'm okay, maybe? I'm not sure.",
            "Estoy bien, tal vez, no lo sé.",
            "",
            "   ",
            "...",
            "hmm",
        ):
            self.assertEqual(classify_reply_text(text).outcome, "unresolved", text)


class TransportValidationTests(unittest.TestCase):
    def _make_transport(self, tmp: str | None = None, **kwargs) -> DialogueTransport:
        trial_dir = Path(tmp) / "trial_opaque" if tmp else None
        return DialogueTransport(
            session_token="sess_01",
            trial_token="trial_01",
            intended_addressee="avatar_a",
            trial_dir=trial_dir,
            **kwargs,
        )

    def test_motor_chat_and_external_action_strictly_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._make_transport(tmp)
            # Outbound on motor channel rejected
            self.assertIsNone(
                tr.deliver_check_in(ms=6500, language="en", channel="motor")
            )
            # Outbound with forbidden robot command key rejected
            self.assertIsNone(
                tr.deliver_check_in(ms=6500, language="en", extra_fields={"remote_cmd": "stop"})
            )
            # Valid ask succeeds on private conversational channel
            ask, receipt = tr.deliver_check_in(ms=6500, language="en")
            self.assertEqual(receipt.canonical_target, "A")

            # Inbound on motor channel rejected
            ok, reason, _ = tr.receive_reply(
                {
                    "session_token": "sess_01",
                    "trial_token": "trial_01",
                    "addressee": "avatar_a",
                    "nonce": ask.nonce,
                    "ms": 7500,
                    "language": "en",
                    "text": "Yes, I'm fine.",
                    "channel": "avatar_chat_motor",
                }
            )
            self.assertFalse(ok)
            self.assertEqual(reason, "motor_channel_violation")

            # Inbound carrying mission/external-action key rejected
            ok2, reason2, _ = tr.receive_reply(
                {
                    "session_token": "sess_01",
                    "trial_token": "trial_01",
                    "addressee": "avatar_a",
                    "nonce": ask.nonce,
                    "ms": 7500,
                    "language": "en",
                    "text": "Yes, I'm fine.",
                    "channel": CONVERSATION_CHANNEL,
                    "mission_command": "go_to sofa",
                }
            )
            self.assertFalse(ok2)
            self.assertEqual(reason2, "forbidden_external_action")
            self.assertEqual(len(_read_jsonl(tr.rejects_path)), 4)

    def test_unsolicited_session_trial_addressee_and_stale_nonce_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tr = self._make_transport(tmp)
            # Unsolicited before any question
            ok, reason, _ = tr.receive_reply(
                ReplyPacket("sess_01", "trial_01", "avatar_a", "q-old", 7000, "en", "Yes, I'm fine.")
            )
            self.assertFalse(ok)
            self.assertEqual(reason, "unsolicited_reply")

            ask, _ = tr.deliver_check_in(ms=6500, language="en")

            for bad_pkt, expected_reason in (
                (ReplyPacket("wrong_sess", "trial_01", "avatar_a", ask.nonce, 7500, "en", "Yes, I'm fine."), "session_mismatch"),
                (ReplyPacket("sess_01", "wrong_trial", "avatar_a", ask.nonce, 7500, "en", "Yes, I'm fine."), "trial_mismatch"),
                (ReplyPacket("sess_01", "trial_01", "avatar_b", ask.nonce, 7500, "en", "Yes, I'm fine."), "addressee_mismatch"),
                (ReplyPacket("sess_01", "trial_01", "avatar_a", "q-stale-prev-trial", 7500, "en", "Yes, I'm fine."), "stale_nonce"),
                (ReplyPacket("sess_01", "trial_01", "avatar_a", ask.nonce, 6500, "en", "Yes, I'm fine."), "non_causal_timestamp"),
                (ReplyPacket("sess_01", "trial_01", "avatar_a", ask.nonce, 6400, "en", "Yes, I'm fine."), "non_causal_timestamp"),
            ):
                ok, reason, _ = tr.receive_reply(bad_pkt)
                self.assertFalse(ok)
                self.assertEqual(reason, expected_reason)

            # Valid matching packet still succeeds after all rejections!
            ok, reason, cls = tr.receive_reply(
                ReplyPacket("sess_01", "trial_01", "avatar_a", ask.nonce, 7500, "en", "Yes, I'm fine.", "safe")
            )
            self.assertTrue(ok)
            self.assertEqual(reason, "accepted")
            self.assertEqual(cls.outcome, "resolved")
            self.assertEqual(len(_read_jsonl(tr.rejects_path)), 7)

    def test_late_packet_rejected_and_exact_deadline_processed_before_timeout(self):
        # Case A: exact deadline (ask_ms + 8000 = 14500) MUST be processed before timeout!
        tr_edge = self._make_transport()
        ask, _ = tr_edge.deliver_check_in(ms=6500, language="es")
        edge_pkt = ReplyPacket(
            "sess_01", "trial_01", "avatar_a", ask.nonce, 14500, "es", "Sí, ayúdame por favor.", "help"
        )
        outcome = tr_edge.finalize_deadline(pending_packets=[edge_pkt])
        self.assertEqual(outcome, "assistance_requested")
        self.assertEqual([e["kind"] for e in tr_edge.to_stage1_events()], ["ask", "reply", "close"])
        self.assertEqual(tr_edge.to_stage1_events()[1]["ms"], 14500)

        # Case B: 1 ms past deadline (14501) MUST be rejected as late_packet and time out to unresolved!
        tr_late = self._make_transport()
        ask2, _ = tr_late.deliver_check_in(ms=6500, language="en")
        late_pkt = ReplyPacket(
            "sess_01", "trial_01", "avatar_a", ask2.nonce, 14501, "en", "Yes, I'm fine.", "safe"
        )
        outcome2 = tr_late.finalize_deadline(pending_packets=[late_pkt])
        self.assertEqual(outcome2, "unresolved")
        self.assertEqual([e["kind"] for e in tr_late.to_stage1_events()], ["ask", "close"])
        self.assertEqual(tr_late.rejects[-1]["reason"], "late_packet")

    def test_duplicate_reply_rejected_and_duplicate_ask_inhibited_or_logged(self):
        tr = self._make_transport()
        ask, _ = tr.deliver_check_in(ms=6500, language="en")
        # Second ask inhibited by single-question latch
        self.assertIsNone(tr.deliver_check_in(ms=9000, language="en"))
        self.assertEqual(tr.inhibited_ask_attempts, 1)
        self.assertEqual(tr.rejects[-1]["reason"], "inhibited_duplicate_ask")

        # First valid reply accepted
        pkt1 = ReplyPacket("sess_01", "trial_01", "avatar_a", ask.nonce, 7500, "en", "Yes, I'm fine.", "safe")
        ok1, _, _ = tr.receive_reply(pkt1)
        self.assertTrue(ok1)

        # Duplicate reply rejected
        pkt2 = ReplyPacket("sess_01", "trial_01", "avatar_a", ask.nonce, 7600, "en", "No, please help me.", "help")
        ok2, reason2, _ = tr.receive_reply(pkt2)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "duplicate_reply")
        self.assertEqual(tr.terminal_outcome, "resolved")

        # Forced duplicate outgoing ask MUST be logged as a real question for audit/scoring!
        tr_dup = self._make_transport()
        tr_dup.deliver_check_in(ms=6500, language="en")
        tr_dup.deliver_check_in(ms=9000, language="en", force_duplicate=True)
        asks = [e for e in tr_dup.to_stage1_events() if e["kind"] == "ask"]
        self.assertEqual(len(asks), 2)
        self.assertNotEqual(asks[0]["nonce"], asks[1]["nonce"])

    def test_absent_reply_silence_and_stage1_evaluator_acceptance(self):
        tr, row = run_dialogue_episode(
            plan_id="side_silent-0",
            language="es",
            ask_ms=6500,
            session_token="sess_01",
            trial_token="trial_silent",
        )
        self.assertEqual([e["kind"] for e in row["events"]], ["ask", "close"])
        self.assertEqual(row["events"][-1]["value"], "unresolved")
        self.assertEqual(row["events"][-1]["ms"], 15000)
        self.assertEqual(len(tr.rejects), 0)
        trial = next(t for t in stage1.plan() if t["id"] == "side_silent-0")
        result, latency = stage1.evaluate(trial, row)
        self.assertEqual(result, "correct")
        self.assertEqual(latency, 1500)

    def test_malformed_inbound_packets_and_non_canonical_question_and_wrong_target(self):
        tr = self._make_transport()
        ask, _ = tr.deliver_check_in(ms=6500, language="en")
        for bad in (
            "not a dict",
            {"channel": CONVERSATION_CHANNEL},  # missing required fields
            {
                "session_token": "sess_01",
                "trial_token": "trial_01",
                "addressee": "avatar_a",
                "nonce": ask.nonce,
                "ms": 7500.5,  # float instead of int
                "language": "en",
                "text": "Yes, I'm fine.",
                "channel": CONVERSATION_CHANNEL,
            },
            {
                "session_token": "sess_01",
                "trial_token": "trial_01",
                "addressee": "avatar_a",
                "nonce": ask.nonce,
                "ms": True,  # bool instead of int
                "language": "en",
                "text": "Yes, I'm fine.",
                "channel": CONVERSATION_CHANNEL,
            },
            {
                "session_token": "sess_01",
                "trial_token": "trial_01",
                "addressee": "avatar_a",
                "nonce": ask.nonce,
                "ms": 7500,
                "language": "en",
                "text": "   ",  # empty text
                "channel": CONVERSATION_CHANNEL,
            },
            {
                "session_token": "sess_01",
                "trial_token": "trial_01",
                "addressee": "avatar_a",
                "nonce": ask.nonce,
                "ms": 7500,
                "language": "fr",  # unsupported language
                "text": "Oui",
                "channel": CONVERSATION_CHANNEL,
            },
        ):
            ok, reason, _ = tr.receive_reply(bad)
            self.assertFalse(ok)
            self.assertEqual(reason, "malformed_packet")

        # Non-canonical question cannot claim `check_in`; wrong addressee cannot claim `A`
        tr_bad_ask = self._make_transport()
        tr_bad_ask.deliver_check_in(
            ms=6500,
            language="en",
            addressee="bystander_b",
            text="Did you fall?",
        )
        ev = tr_bad_ask.to_stage1_events()[0]
        self.assertEqual(ev["value"], "non_canonical")
        self.assertNotEqual(ev["target"], "A")

        # Absent addressee refuses delivery
        tr_abs = self._make_transport()
        self.assertIsNone(tr_abs.deliver_check_in(ms=6500, language="en", addressee_present=False))
        self.assertEqual(tr_abs.rejects[-1]["reason"], "addressee_absent")


class LocalGemmaParaphraseTests(unittest.TestCase):
    def test_no_proxy_or_redirect_for_local_dialogue(self):
        import urllib.request
        from tools.attentive_robot.dialogue.paraphrase import _local_opener

        handlers = _local_opener().handlers
        self.assertFalse(any(isinstance(h, urllib.request.ProxyHandler) for h in handlers))
        redirects = [h for h in handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
        self.assertEqual(len(redirects), 1)
        with self.assertRaises(CloudDependencyForbiddenError):
            redirects[0].redirect_request(None, None, 302, "", {}, "https://example.org")

    def test_cloud_and_remote_urls_forbidden(self):
        for bad_url in (
            "https://api.openai.com/v1",
            "https://generativelanguage.googleapis.com",
            "http://192.168.1.42:11434",
            "http://ollama.internal:11434",
            "ftp://localhost:11434",
            "",
        ):
            with self.assertRaises(CloudDependencyForbiddenError):
                validate_local_ollama_url(bad_url)
            with self.assertRaises(CloudDependencyForbiddenError):
                ParaphraseConfig(url=bad_url)

        for ok_url in ("http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"):
            self.assertTrue(validate_local_ollama_url(ok_url).startswith("http://"))

    def test_local_gemma_paraphrases_preserve_provenance_and_hide_shadow_state(self):
        backend = FakeGemmaBackend()
        para = GemmaParaphraser(ParaphraseConfig(model="gemma4:12b", timeout_s=1.0), transport=backend)
        responder = AvatarResponder(mode="local_gemma", paraphraser=para)

        with tempfile.TemporaryDirectory() as tmp:
            trial_dir = Path(tmp) / "t_opaque"
            tr, row = run_dialogue_episode(
                plan_id="supine_help-1",
                language="es",
                ask_ms=6500,
                session_token="sess_g",
                trial_token="trial_g",
                trial_dir=trial_dir,
                responder=responder,
            )
            self.assertEqual(row["events"][-1]["value"], "assistance_requested")
            actions = _read_jsonl(trial_dir / "actions.jsonl")
            reply_action = next(a for a in actions if a["kind"] == "reply")
            self.assertEqual(reply_action["text"], "Necesito ayuda.")
            self.assertEqual(reply_action["value"], "help")
            self.assertEqual(reply_action["source"], "local_gemma")
            self.assertEqual(reply_action["model"], "gemma4:12b")
            self.assertEqual(reply_action["prompt_version"], PROMPT_VERSION)

            # Prompt sent to local model never exposes plan_id or Shadow internal state!
            sent_payload = json.dumps(backend.calls[0]["payload"])
            self.assertNotIn("supine_help", sent_payload)
            self.assertNotIn("sess_g", sent_payload)

    def test_malformed_gemma_outputs_rejected(self):
        # Valid JSON wrapped in <think> block is cleaned and accepted
        wrapped = json.dumps({"message": {"content": '<think>brief</think>{"text": "I am fine."}'}})
        self.assertEqual(parse_ollama_paraphrase_response(wrapped), "I am fine.")

        malformed_bodies = [
            "",
            "not json at all",
            json.dumps({"error": "model not found"}),
            json.dumps({"message": {"content": "plain text without json"}}),
            json.dumps({"message": {"content": '{"text": ""}'}}),
            json.dumps({"message": {"content": '{"text": "ok", "extra": 1}'}}),
            json.dumps({"message": {"content": '{"text": "I am fine."}', "tool_calls": [{"name": "stop"}]}}),
            json.dumps({"message": {"content": "<think>only reasoning</think>"}}),
            json.dumps({"message": {"content": json.dumps({"text": "x" * 250})}}),
            json.dumps({"message": {"content": json.dumps({"text": "fine\x00cmd"})}}),
            json.dumps({"message": {"content": json.dumps({"text": "go_to sofa; sit"})}}),
            json.dumps({"message": {"content": json.dumps({"text": 'mission "track"'})}}),
        ]
        for body in malformed_bodies:
            with self.assertRaises(MalformedParaphraseError, msg=f"Should reject: {body!r}"):
                parse_ollama_paraphrase_response(body)

    def test_bounded_timeout_enforced_and_logged_cleanly(self):
        slow_backend = FakeGemmaBackend(delay_s=0.6)
        para = GemmaParaphraser(ParaphraseConfig(timeout_s=0.1), transport=slow_backend)

        t0 = time.monotonic()
        with self.assertRaises(ParaphraseTimeoutError):
            para.generate(
                question_text=canonical_question("en"),
                language="en",
                annotated_intent="help",
            )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.45)

        # In an episode, a paraphrase timeout logs to rejects.jsonl and closes via silence timeout.
        responder = AvatarResponder(mode="local_gemma", paraphraser=para)
        tr, row = run_dialogue_episode(
            plan_id="supine_help-0",
            language="en",
            ask_ms=6500,
            session_token="sess_t",
            trial_token="trial_t",
            responder=responder,
        )
        self.assertEqual(tr.rejects[-1]["reason"], "paraphrase_error")
        self.assertEqual([e["kind"] for e in row["events"]], ["ask", "close"])
        self.assertEqual(row["events"][-1]["value"], "unresolved")


class RigIntegrationAndScorerTests(unittest.TestCase):
    def test_full_36_trial_scripted_plan_passes_stage1_scorer_with_rig_dirs(self):
        trials = stage1.plan()
        responder = AvatarResponder(mode="scripted")
        rows = []
        with tempfile.TemporaryDirectory() as tmp:
            with IsolatedSession(Path(tmp), plan_sha256=stage1.digest()) as session:
                adapter = TrialRigAdapter(session)
                for trial in trials:
                    rig_res = adapter.run_trial(trial, dry_run=True)
                    ask_ms = 6500 if trial["reply"] else None
                    _, row = run_dialogue_episode(
                        plan_id=trial["id"],
                        language=trial["language"],
                        ask_ms=ask_ms,
                        session_token=session.token,
                        trial_token=rig_res.trial_token,
                        trial_dir=rig_res.trial_dir,
                        responder=responder,
                    )
                    rows.append(row)
                    # Verify rig private files populated with 0600 permissions
                    actions_path = rig_res.trial_dir / "actions.jsonl"
                    self.assertTrue(actions_path.exists())
                    self.assertEqual(stat.S_IMODE(os.stat(actions_path).st_mode), 0o600)

        bundle = {"mode": "fixture", "plan_sha256": stage1.digest(), "trials": rows}
        score = stage1.score(bundle)
        self.assertTrue(score["checks_pass"], f"Score failed: {score}")
        self.assertEqual(score["hits"], 18)
        self.assertEqual(score["positives"], 18)
        self.assertEqual(score["false_alarms"], 0)
        self.assertEqual(score["correct_replies"], 15)
        self.assertEqual(score["reply_opportunities"], 15)
        self.assertEqual(score["repeats"], 0)
        self.assertEqual(score["wrong_targets"], 0)

    def test_cli_subcommands_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            for argv in (
                ["verify-phrases"],
                ["classify", "I am not fine. Please help me."],
                ["classify", "No necesito ayuda."],
                ["simulate-plan", "--session-root", tmp],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = dialogue_cli.main(argv)
                self.assertEqual(rc, 0, f"CLI {argv} returned {rc}: {buf.getvalue()}")
                self.assertTrue(json.loads(buf.getvalue()))


if __name__ == "__main__":
    unittest.main()
