#pragma once
/*
 * llm_client.h — the chat backend the language agent talks to. Two implementations: OllamaClient (a local model
 * served by ollama) and ClaudeClient (the Anthropic Messages API); `[LLM] backend` picks one (make_llm_client).
 *
 * Messages and tools stay OLLAMA-SHAPED at this interface ({role, content, images?, tool_calls?}; function schemas),
 * and tool calls come back ollama-shaped ({function:{name, arguments:<object>}}): ClaudeClient translates at its
 * edge (anthropic_wire.h), so no caller knows which backend is behind it.
 *
 * ONE request in flight: chat() returns false while another runs. Main (GUI) thread only.
 */

#include <cstdint>
#include <functional>
#include <optional>

#include <QJsonArray>
#include <QString>

namespace rc::chat
{

/// What one chat() request changes from the config (the planner: another model, temperature 0, no streaming).
/// ClaudeClient ignores `temperature` (current Claude models reject it) and always streams.
struct RequestOptions
{
    QString model;                       ///< empty = the backend's configured model
    std::optional<double> temperature;   ///< nullopt = the backend's configured temperature
    bool stream = true;                  ///< false: one JSON reply (on_token gets the whole content once)
};

struct ChatStats
{
    std::int64_t eval_count = 0;           ///< generated tokens
    std::int64_t prompt_eval_count = 0;    ///< prompt tokens (Claude: uncached + cache read + cache write)
    double total_ms = 0.0;                 ///< server-side total_duration (ollama only)
    double first_token_ms = -1.0;          ///< client-side, request sent → first content/tool call
    double wall_ms = 0.0;                  ///< client-side, request sent → done
    QString done_reason;
};

class LlmClient
{
public:
    struct Callbacks
    {
        std::function<void(const QString&)> on_token;
        std::function<void(const QJsonArray&)> on_tool_calls;   ///< ollama-shaped tool calls, all of them, once
        std::function<void(const ChatStats&)> on_done;
        std::function<void(const QString&)> on_error;
    };
    struct PingResult
    {
        bool server_up = false;
        bool model_present = false;
        QString version;
        QString message;   ///< human-readable summary (warning when the model is missing)
    };

    virtual ~LlmClient() = default;

    virtual void ping(std::function<void(const PingResult&)> done) = 0;
    virtual void warmup() = 0;
    virtual bool chat(const QJsonArray& messages, const QJsonArray& tools, Callbacks cb, const RequestOptions& opt = {}) = 0;
    virtual void cancel() = 0;
    [[nodiscard]] virtual bool busy() const = 0;
    [[nodiscard]] virtual QString model() const = 0;           ///< the chat model, for logs and the status bar
    [[nodiscard]] virtual QString planner_model() const = 0;   ///< plan_mission's planner request (falls back to model())
    [[nodiscard]] virtual QString backend_name() const = 0;    ///< "ollama" | "anthropic"
};

}   // namespace rc::chat
