#include "claude_client.h"

#include <QDateTime>
#include <QJsonDocument>
#include <QNetworkRequest>
#include <QProcess>
#include <QUrl>
#include <QtGlobal>

namespace rc::chat
{

namespace
{
std::int64_t now_ms() { return QDateTime::currentMSecsSinceEpoch(); }
constexpr std::int64_t kRefreshMarginMs = 5 * 60 * 1000;   // renew the OAuth token this long before it expires
}   // namespace

ClaudeClient::ClaudeClient(ClaudeConfig cfg) : cfg_(std::move(cfg)), nam_(std::make_unique<QNetworkAccessManager>())
{
    first_token_timer_.setSingleShot(true);
    QObject::connect(&first_token_timer_, &QTimer::timeout, &ctx_, [this]()
    {
        if (not busy_ or got_first_) return;
        finish_with_error(QStringLiteral("no answer from %1 after %2 s").arg(cfg_.model).arg(cfg_.first_token_timeout_ms / 1000));
    });
}

ClaudeClient::~ClaudeClient()
{
    ++generation_;
    teardown();
}

QNetworkRequest ClaudeClient::make_request(const QString& path, int transfer_timeout_ms) const
{
    QNetworkRequest req{QUrl(cfg_.base_url + path)};
    req.setHeader(QNetworkRequest::ContentTypeHeader, QStringLiteral("application/json"));
    req.setRawHeader("anthropic-version", "2023-06-01");
    if (token_is_api_key_) req.setRawHeader("x-api-key", token_.toUtf8());
    else req.setRawHeader("Authorization", "Bearer " + token_.toUtf8());
    if (transfer_timeout_ms > 0) req.setTransferTimeout(transfer_timeout_ms);
    return req;
}

// ── credentials ─────────────────────────────────────────────────────────────────────────────────────────────────

void ClaudeClient::with_token(std::function<void(const QString&)> then)
{
    if (const QByteArray key = qgetenv("ANTHROPIC_API_KEY"); not key.isEmpty())
    {
        token_ = QString::fromUtf8(key);
        token_is_api_key_ = true;
        then({});
        return;
    }
    if (not token_.isEmpty() and (token_expiry_ms_ == 0 or now_ms() < token_expiry_ms_ - kRefreshMarginMs))
    {
        then({});
        return;
    }
    token_waiters_.push_back(std::move(then));
    if (not ant_running_) run_ant();
}

void ClaudeClient::run_ant()
{
    ant_running_ = true;
    auto* p = new QProcess(&ctx_);
    auto* timeout = new QTimer(p);
    timeout->setSingleShot(true);
    const auto settle = [this, p](const QString& error)
    {
        ant_running_ = false;
        p->deleteLater();
        auto waiters = std::move(token_waiters_);
        token_waiters_.clear();
        for (auto& w : waiters) w(error);
    };
    QObject::connect(timeout, &QTimer::timeout, p, [p]() { p->kill(); });
    QObject::connect(p, &QProcess::errorOccurred, p, [this, p, settle](QProcess::ProcessError e)
    {
        if (e == QProcess::FailedToStart)
            settle(QStringLiteral("cannot run `%1` (install the Anthropic CLI, or set ANTHROPIC_API_KEY)").arg(cfg_.ant_path));
    });
    QObject::connect(p, &QProcess::finished, p, [this, p, settle](int code, QProcess::ExitStatus st)
    {
        if (st != QProcess::NormalExit or code != 0)
        {
            settle(QStringLiteral("`ant auth print-credentials` failed (run `ant auth login`): %1")
                       .arg(QString::fromUtf8(p->readAllStandardError()).left(200).trimmed()));
            return;
        }
        const auto doc = QJsonDocument::fromJson(p->readAllStandardOutput());
        const QString tok = doc.object().value("access_token").toString();
        if (tok.isEmpty()) { settle(QStringLiteral("`ant auth print-credentials` returned no access_token (run `ant auth login`)")); return; }
        token_ = tok;
        token_is_api_key_ = false;
        const double exp = doc.object().value("expires_at").toDouble(0.0);   // epoch seconds (ms tolerated)
        token_expiry_ms_ = exp <= 0.0 ? 0 : static_cast<std::int64_t>(exp > 1e12 ? exp : exp * 1000.0);
        settle({});
    });
    p->start(cfg_.ant_path, {QStringLiteral("auth"), QStringLiteral("print-credentials")});
    timeout->start(cfg_.ant_timeout_ms);
}

// ── ping / chat ─────────────────────────────────────────────────────────────────────────────────────────────────

void ClaudeClient::ping(std::function<void(const PingResult&)> done)
{
    with_token([this, done](const QString& error)
    {
        if (error.isEmpty()) { ping_get(done, true); return; }
        PingResult res;
        res.message = error;
        if (done) done(res);
    });
}

void ClaudeClient::ping_get(std::function<void(const PingResult&)> done, bool retry_ok)
{
    auto* r = nam_->get(make_request(QStringLiteral("/v1/models/") + cfg_.model, 5000));
    QObject::connect(r, &QNetworkReply::finished, &ctx_, [this, r, done, retry_ok]()
    {
        r->deleteLater();
        const int http = r->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
        if (http == 401 and retry_ok and not token_is_api_key_)
        {   // a stale cached token: fetch a fresh one, ask once more
            token_.clear();
            with_token([this, done](const QString& e)
            {
                if (e.isEmpty()) { ping_get(done, false); return; }
                PingResult x;
                x.message = e;
                if (done) done(x);
            });
            return;
        }
        PingResult res;
        res.version = QStringLiteral("anthropic");
        res.server_up = http > 0 and http != 401 and http != 403 and http < 500;
        res.model_present = http == 200;
        if (http == 200) res.message = QStringLiteral("anthropic API, model %1 ready").arg(cfg_.model);
        else if (http == 404) res.message = QStringLiteral("anthropic API up, but model %1 was not found").arg(cfg_.model);
        else if (http == 401 or http == 403) res.message = QStringLiteral("anthropic API refused the credentials (HTTP %1): run `ant auth login`").arg(http);
        else res.message = QStringLiteral("anthropic API not reachable (%1)").arg(http > 0 ? QStringLiteral("HTTP %1").arg(http) : r->errorString());
        if (done) done(res);
    });
}

bool ClaudeClient::chat(const QJsonArray& messages, const QJsonArray& tools, Callbacks cb, const RequestOptions& opt)
{
    if (busy_) return false;
    const std::uint64_t gen = ++generation_;
    busy_ = true;
    cb_ = std::move(cb);
    sse_ = anthropic::SseStream{};
    raw_.clear();
    stats_ = ChatStats{};
    got_first_ = false;
    finished_ = false;
    retried_ = false;
    t0_ms_ = now_ms();

    anthropic::RequestParams p{.model = opt.model.isEmpty() ? cfg_.model : opt.model, .max_tokens = cfg_.max_tokens, .effort = cfg_.effort};
    body_ = QJsonDocument(anthropic::build_request(messages, tools, p)).toJson(QJsonDocument::Compact);

    first_token_timer_.start(cfg_.first_token_timeout_ms);   // also bounds the token fetch
    with_token([this, gen](const QString& error)
    {
        if (gen != generation_ or finished_) return;
        if (not error.isEmpty()) { finish_with_error(error); return; }
        send();
    });
    return true;
}

void ClaudeClient::send()
{
    const std::uint64_t gen = generation_;
    sse_ = anthropic::SseStream{};
    raw_.clear();
    reply_ = nam_->post(make_request(QStringLiteral("/v1/messages"), cfg_.transfer_timeout_ms), body_);
    QNetworkReply* r = reply_.data();
    QObject::connect(r, &QNetworkReply::readyRead, &ctx_, [this, r, gen]()
    {
        if (gen != generation_ or finished_) return;
        const QByteArray chunk = r->readAll();
        if (raw_.size() < 8192) raw_.append(chunk.left(8192 - raw_.size()));
        apply_events(sse_.feed(std::string_view(chunk.constData(), static_cast<std::size_t>(chunk.size()))));
    });
    QObject::connect(r, &QNetworkReply::finished, &ctx_, [this, r, gen]() { on_finished(r, gen); });
}

void ClaudeClient::apply_events(const std::vector<anthropic::SseStream::Event>& evs)
{
    using Kind = anthropic::SseStream::Event::Kind;
    const std::uint64_t gen = generation_;
    for (const auto& e : evs)
    {
        if (finished_ or gen != generation_) return;
        if (e.kind != Kind::done and e.kind != Kind::error and not got_first_)
        {
            got_first_ = true;
            first_token_timer_.stop();
            stats_.first_token_ms = static_cast<double>(now_ms() - t0_ms_);
        }
        switch (e.kind)
        {
            case Kind::text: if (cb_.on_token) cb_.on_token(e.text); break;
            case Kind::activity: break;
            case Kind::error: finish_with_error(e.text); return;
            case Kind::done: finish_ok(); return;
        }
    }
}

void ClaudeClient::on_finished(QNetworkReply* r, std::uint64_t gen)
{
    r->deleteLater();
    if (gen != generation_ or finished_) return;
    const QByteArray rest = r->readAll();
    if (raw_.size() < 8192) raw_.append(rest.left(8192 - raw_.size()));
    apply_events(sse_.feed(std::string_view(rest.constData(), static_cast<std::size_t>(rest.size()))));
    if (finished_ or gen != generation_) return;
    apply_events(sse_.flush());
    if (finished_ or gen != generation_) return;

    const int http = r->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    if (http == 401 and not retried_ and not token_is_api_key_)
    {   // the cached token went stale: fetch a fresh one and send the same request once more
        retried_ = true;
        token_.clear();
        reply_.clear();
        with_token([this, gen](const QString& error)
        {
            if (gen != generation_ or finished_) return;
            if (not error.isEmpty()) { finish_with_error(error); return; }
            send();
        });
        return;
    }
    if (http != 200 and http != 0)
    {
        const QString msg = anthropic::error_message(raw_);
        finish_with_error(QStringLiteral("HTTP %1: %2").arg(http).arg(msg.isEmpty() ? r->errorString() : msg));
        return;
    }
    if (r->error() != QNetworkReply::NoError) { finish_with_error(r->errorString()); return; }
    finish_with_error(QStringLiteral("the stream ended without a final message_stop"));
}

void ClaudeClient::finish_ok()
{
    if (finished_) return;
    finished_ = true;
    first_token_timer_.stop();
    stats_.wall_ms = static_cast<double>(now_ms() - t0_ms_);
    stats_.eval_count = sse_.output_tokens();
    stats_.prompt_eval_count = sse_.prompt_tokens();
    stats_.done_reason = sse_.stop_reason();
    auto cb = std::move(cb_);
    cb_ = {};
    const QJsonArray calls = sse_.tool_calls();
    ++generation_;
    teardown();
    busy_ = false;
    if (not calls.isEmpty() and cb.on_tool_calls) cb.on_tool_calls(calls);
    if (cb.on_done) cb.on_done(stats_);
}

void ClaudeClient::finish_with_error(const QString& msg)
{
    if (finished_) return;
    finished_ = true;
    first_token_timer_.stop();
    auto cb = std::move(cb_);
    cb_ = {};
    ++generation_;
    teardown();
    busy_ = false;
    if (cb.on_error) cb.on_error(msg);
}

void ClaudeClient::cancel()
{
    if (not busy_) return;
    finish_with_error(QStringLiteral("cancelled"));
}

void ClaudeClient::teardown()
{
    first_token_timer_.stop();
    if (QNetworkReply* r = reply_.data(); r != nullptr)
    {
        reply_.clear();
        if (r->isRunning()) r->abort();   // its finished() lambda sees a stale generation and only deleteLater()s
    }
}

}   // namespace rc::chat
