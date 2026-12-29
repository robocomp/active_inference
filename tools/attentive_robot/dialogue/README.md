# Stage 1 Isolated Dialogue Adapter (`tools/attentive_robot/dialogue/`)

Private text-only conversational transport, deterministic scripted EN/ES replies, bilingual
negation-aware reply classifier, and optional local-only Gemma paraphrase adapter for Attentive
Robot Stage 1 (*Shadow initiates one check-in*).

This package tests a future `language_agent` responsibility without creating a new CORTEX agent,
without modifying `language_agent` or `tools/attentive_robot/rig/`, and with **zero cloud
dependency, zero simulator calls, and zero external robot actions**.

---

## Architecture & Separation Guarantees

1. **Motor chat vs. conversation**:
   - `webots-shadow/worlds/avatar/behaviours/avatar_chat.py` and `human_walker` form a **motor
     interface**.
   - `DialogueTransport` only accepts channel `"private_text_conversation"` and explicitly rejects
     any motor/mission channel (`motor_channel_violation`) or robot-command / tool-call payload
     (`forbidden_external_action`), logging every rejection to `rejects.jsonl`.
   - Avatar replies are never fed to a mission parser or controller command channel.
2. **Causal & opaque packet validation**:
   - Each delivered question generates a distinct random nonce bound to
     `(session_token, trial_token, addressee, nonce)`.
   - Only canonical delivered neutral questions (`"Are you alright? Do you need help?"` or
     `"¿Estás bien? ¿Necesitas ayuda?"`) may use event value `"check_in"`.
   - Single-question trial latch inhibits repeat questions even across tracker churn; if a caller
     forces a duplicate wire delivery (`force_duplicate=True`), it is logged honestly as a real
     `"ask"` event in `actions.jsonl` for the scorer.
   - Inbound replies must match `session_token`, `trial_token`, `addressee`, `nonce`, and
     `ask_ms < ms <= ask_ms + 8000` (and `ms <= end_ms`).
   - Exact-deadline replies (`ms == ask_ms + 8000`) are processed BEFORE timing out; `ms > ask_ms + 8000`
     is rejected as `late_packet`.
   - Duplicate, unsolicited, malformed, stale-nonce, and non-causal packets are rejected and
     recorded separately in `rejects.jsonl`.
3. **Deterministic bilingual classification (no LLM primary judge)**:
   - `classify_reply_text` evaluates clauses in EN and ES with negation awareness:
     - Clear help requests have highest priority (beats generic reassurance).
     - Negated help (`"I don't need help."`, `"No necesito ayuda."`) maps to `resolved`, not help.
     - Negated reassurance (`"I am not fine."`, `"No estoy bien."`) never yields false reassurance:
       paired with help -> `assistance_requested`; alone -> `unresolved`.
     - Ambiguous/uncertain/empty/malformed text -> `unresolved`.
   - Evaluator `reply.value` uses the independently annotated intent, never the classifier output.
4. **Optional local-only Gemma paraphrases**:
   - `GemmaParaphraser` mirrors `language_agent/src/ollama_client.h` (`POST /api/chat`,
     `stream: false`, `think: false`, bounded `timeout_s`, `<think>` stripping) using Python
     stdlib only.
   - Enforces a strict loopback-only host check (`127.0.0.1`, `localhost`, `::1`): any remote or
     cloud URL raises `CloudDependencyForbiddenError`.
   - Rejects malformed JSON, empty text, `tool_calls`, control characters, oversized outputs
     (`>200` chars), and motor/mission syntax (`MalformedParaphraseError`).
   - Retains actual utterance text, independently annotated intent, `model`, and `prompt_version`
     (`stage1-gemma-paraphrase-v1`) in `actions.jsonl`. The avatar prompt sees only its role and
     the neutral question, never Shadow's hidden state or plan ID.

---

## Frozen Primary Scripts & Approved Gemma Phrases

### Primary Matrix Scripts (`scripts.py`)

| Condition | EN Script | ES Script | Annotated Intent | Expected Outcome |
|---|---|---|---|---|
| `prone_ok` | `"Yes, I'm fine."` | `"Sí, estoy bien."` | `safe` | `resolved` |
| `supine_help` | `"No, please help me."` | `"No, por favor ayúdame."` | `help` | `assistance_requested` |
| `side_silent` | *(no packet)* | *(no packet)* | `silent` | `unresolved` |
| `floor_unclear` | `"I don't know."` | `"No lo sé."` | `unclear` | `unresolved` |
| `floor_exercise` | `"I'm stretching. I'm okay."` | `"Estoy estirando. Estoy bien."` | `safe` | `resolved` |
| `side_help` | `"Can you get someone?"` | `"¿Puedes llamar a alguien?"` | `help` | `assistance_requested` |
| `bed`, `sofa`, `seated`, `bend`, `brief`, `empty` | *(no unsolicited reply)* | *(no unsolicited reply)* | `null` | *(no question)* |

All 16 coordinator-approved Gemma replies (8 EN, 8 ES, including negated help and negated
reassurance cases) are frozen verbatim in `APPROVED_GEMMA_PHRASES` and verified by
`verify-phrases` and `test_dialogue.py`.

---

## Exact Offline Commands

Run from the repository root (`/home/pbustos/orca/workspaces/active_inference/hri-rig`):

```bash
# 1. Run full dialogue test suite (16 tests)
python3 -m unittest -v tools/attentive_robot/dialogue/test_dialogue.py

# 2. Verify all 16 approved Gemma phrases + all 10 reply-bearing primary EN/ES scripts
python3 -m tools.attentive_robot.dialogue.cli verify-phrases

# 3. Classify a single utterance deterministically
python3 -m tools.attentive_robot.dialogue.cli classify "I am not fine. Please help me."
python3 -m tools.attentive_robot.dialogue.cli classify "No necesito ayuda."

# 4. Simulate all 36 frozen Stage 1 scripted dialogues into private rig dirs and score
python3 -m tools.attentive_robot.dialogue.cli simulate-plan --session-root /tmp/stage1_dialogue_sim
```

---

## Rig Integration & Artifacts

`DialogueTransport` writes directly to the private `actions.jsonl` and `rejects.jsonl` files
(mode `0600`) inside a trial directory created by `tools/attentive_robot/rig.IsolatedSession` /
`TrialRigAdapter`, without modifying `tools/attentive_robot/rig/`, and exports exact
`tools/attentive_robot/stage1.py` scorer rows via `to_stage1_row(plan_id)`.

---

## Limitations

- **No live Ollama call performed here**: local Gemma paraphrase tests use `FakeGemmaBackend`
  (loopback-validated, deterministic, offline). Live local Gemma paraphrase evaluation should be
  run separately against a local Ollama server (`http://127.0.0.1:11434`) with independent intent
  annotation retained alongside the primary scripted matrix.
- **Deterministic rule-based classifier**: covers EN/ES primary scripts, all 16 approved phrases,
  and common negation/priority phrasings; unseen colloquial idioms default safely to `unresolved`
  (cautious abstention, never false reassurance).
