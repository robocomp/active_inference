#pragma once
/*
 * claude_client.h — LlmClient on the Anthropic Messages API (streaming SSE), so the agent can run on claude-sonnet-5-5
 * instead of a local model on ollama. Select with `[LLM] backend = "anthropic"`.
 *
 * The wire work (ollama-shaped messages/tools → request, SSE → tokens/tool calls/usage) is in anthropic_wire.h and is
 * unit-tested offline; this class is the transport, the credentials and the one-request-in-flight rule.
 *
 * AUTH — no key in any file:
 *   · env ANTHROPIC_API_KEY set  → `x-api-key`.
 *   · otherwise the `ant auth login` OAuth profile: `ant auth print-credentials` (a QProcess, async, with a timeout,
 *     main thread) prints a JSON object whose access_token is short-lived and refreshed by `ant` itself. The token is
 *     cached in memory only and renewed ~5 minutes before its expires_at, or on a 401 (then the request is retried
 *     once). It is sent as `Authorization: Bearer` and never logged.
 *
 * Differences from OllamaClient, all forced by the API: temperature is not sent (rejected by current models) and
 * RequestOptions.stream is ignored (always SSE); warmup() is a no-op; the first-token watchdog and the transfer
 * timeout are the same two. Main (GUI) thread only. No Q_OBJECT.
 */

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include <QByteArray>
#include <QNetworkAccessManager>
#include <QNetworkReply>
#include <QObject>
#include <QPointer>
#include <QString>
#include <QTimer>

#include "anthropic_wire.h"
#include "llm_client.h"

namespace rc::chat
{

struct ClaudeConfig
{
    QString base_url = "https://api.anthropic.com";
    QString model = "claude-sonnet-5-5";
    QString planner_model;               ///< empty = `model`
    int max_tokens = 4096;
    QString effort = "low";              ///< output_config.effort: low | medium | high | ...; empty = not sent
    int first_token_timeout_ms = 60000;
    int transfer_timeout_ms = 120000;
    QString ant_path = "ant";            ///< the CLI that prints the OAuth credentials
    int ant_timeout_ms = 15000;
};

class ClaudeClient final : public LlmClient
{
public:
    explicit ClaudeClient(ClaudeConfig cfg);
    ~ClaudeClient() override;

    void ping(std::function<void(const PingResult&)> done) override;
    void warmup() override {}
    bool chat(const QJsonArray& messages, const QJsonArray& tools, Callbacks cb, const RequestOptions& opt = {}) override;
    void cancel() override;
    [[nodiscard]] bool busy() const override { return busy_; }
    [[nodiscard]] QString model() const override { return cfg_.model; }
    [[nodiscard]] QString planner_model() const override { return cfg_.planner_model.isEmpty() ? cfg_.model : cfg_.planner_model; }
    [[nodiscard]] QString backend_name() const override { return QStringLiteral("anthropic"); }
    [[nodiscard]] const ClaudeConfig& config() const { return cfg_; }

private:
    void with_token(std::function<void(const QString& error)> then);   ///< `then("")` once a credential is ready
    void run_ant();
    void ping_get(std::function<void(const PingResult&)> done, bool retry_ok);
    void send();
    void on_finished(QNetworkReply* r, std::uint64_t gen);
    void apply_events(const std::vector<anthropic::SseStream::Event>& evs);
    QNetworkRequest make_request(const QString& path, int transfer_timeout_ms) const;
    void finish_with_error(const QString& msg);
    void finish_ok();
    void teardown();

    ClaudeConfig cfg_;
    QObject ctx_;
    std::unique_ptr<QNetworkAccessManager> nam_;
    QPointer<QNetworkReply> reply_;
    QTimer first_token_timer_;
    anthropic::SseStream sse_;
    Callbacks cb_;
    QByteArray body_;
    QByteArray raw_;                      ///< first bytes of the reply, for the error body of a non-200
    ChatStats stats_;
    std::int64_t t0_ms_ = 0;
    bool busy_ = false;
    bool got_first_ = false;
    bool finished_ = false;
    bool retried_ = false;                ///< the 401 retry has been used
    std::uint64_t generation_ = 0;

    // credentials (memory only, never logged)
    QString token_;
    bool token_is_api_key_ = false;
    std::int64_t token_expiry_ms_ = 0;    ///< 0 = unknown/never
    std::vector<std::function<void(const QString&)>> token_waiters_;
    bool ant_running_ = false;
};

}   // namespace rc::chat
