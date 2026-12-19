// Live check of rc::chat::ClaudeClient against the Anthropic API (costs a few cents; credentials: `ant auth login` or
// ANTHROPIC_API_KEY). Not part of run_tests.sh; run with: tests/run_claude_test.sh [model]
#include "../src/claude_client.h"
#include <QCoreApplication>
#include <QJsonDocument>
#include <QTimer>
#include <functional>
#include <print>

using namespace rc::chat;

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    ClaudeConfig cfg;
    if (argc > 1) cfg.model = argv[1];
    auto* cli = new ClaudeClient(cfg);
    int failures = 0;
    std::vector<std::function<void(std::function<void()>)>> steps;

    const QJsonArray tools{QJsonObject{{"type", "function"}, {"function", QJsonObject{{"name", "cross_door"},
        {"description", "Take the robot through a door of the current room."},
        {"parameters", QJsonObject{{"type", "object"}, {"properties", QJsonObject{{"door", QJsonObject{{"type", "string"},
            {"enum", QJsonArray{"door_19", "door_7", "nearest"}}}}}}, {"required", QJsonArray{"door"}}}}}}}};
    const QString sys = "You are a robot. Answer only from STATE, briefly.";
    const QString state = "STATE:\ncurrent room: room_1\ndoors: door_19 (2.3 m, ahead-left), door_7 (5.1 m, behind-right)\n";

    steps.push_back([&](std::function<void()> next) {
        cli->ping([&, next](const LlmClient::PingResult& r) {
            std::println("[ping] up={} model={} msg='{}'", r.server_up, r.model_present, r.message.toStdString());
            if (not r.server_up or not r.model_present) ++failures;
            next(); }); });
    steps.push_back([&](std::function<void()> next) {   // streaming text
        auto ntok = std::make_shared<int>(0);
        QJsonArray msgs{QJsonObject{{"role", "system"}, {"content", sys}}, QJsonObject{{"role", "user"}, {"content", "How many doors are there? One sentence."}},
                        QJsonObject{{"role", "system"}, {"content", state}}};
        cli->chat(msgs, {}, {.on_token = [ntok](const QString& t) { ++*ntok; std::printf("%s", t.toUtf8().constData()); std::fflush(stdout); },
                             .on_tool_calls = {},
                             .on_done = [&, next, ntok](const ChatStats& s) { std::println("\n[text] tokens_cb={} out={} in={} first={:.0f} ms wall={:.0f} ms reason={}", *ntok, s.eval_count, s.prompt_eval_count, s.first_token_ms, s.wall_ms, s.done_reason.toStdString()); if (*ntok < 1) ++failures; next(); },
                             .on_error = [&, next](const QString& e) { std::println("[text] ERROR {}", e.toStdString()); ++failures; next(); }}); });
    steps.push_back([&](std::function<void()> next) {   // tool call
        QJsonArray msgs{QJsonObject{{"role", "system"}, {"content", sys}}, QJsonObject{{"role", "user"}, {"content", "Cruza la puerta de detrás a la derecha"}},
                        QJsonObject{{"role", "system"}, {"content", state}}};
        auto calls = std::make_shared<QJsonArray>();
        cli->chat(msgs, tools, {.on_token = [](const QString&) {},
                                .on_tool_calls = [calls](const QJsonArray& c) { *calls = c; },
                                .on_done = [&, next, calls](const ChatStats& s) {
                                    std::println("[tool] calls={} first={:.0f} ms wall={:.0f} ms in={} out={}", QJsonDocument(*calls).toJson(QJsonDocument::Compact).toStdString(), s.first_token_ms, s.wall_ms, s.prompt_eval_count, s.eval_count);
                                    if (calls->isEmpty()) { ++failures; } next(); },
                                .on_error = [&, next](const QString& e) { std::println("[tool] ERROR {}", e.toStdString()); ++failures; next(); }}); });
    steps.push_back([&](std::function<void()> next) {   // cancel: on_error("cancelled"), no on_done, busy rule
        QJsonArray msgs{QJsonObject{{"role", "user"}, {"content", "Write a 300-word story about a robot."}}};
        auto got_err = std::make_shared<bool>(false);
        cli->chat(msgs, {}, {.on_token = [](const QString&) {}, .on_tool_calls = {},
                             .on_done = [&](const ChatStats&) { std::println("[cancel] on_done after cancel - BAD"); ++failures; },
                             .on_error = [got_err](const QString& e) { *got_err = true; std::println("[cancel] on_error('{}')", e.toStdString()); }});
        if (cli->chat(QJsonArray{}, {}, {})) { std::println("[cancel] second request accepted while busy - BAD"); ++failures; }
        QTimer::singleShot(600, [&, next, got_err]() { cli->cancel(); QTimer::singleShot(300, [&, next, got_err]() {
            if (not *got_err or cli->busy()) { ++failures; } next(); }); }); });
    steps.push_back([&](std::function<void()> next) {   // an API error (unknown model) reaches on_error with the server's message
        RequestOptions o; o.model = "claude-no-such-model";
        cli->chat(QJsonArray{QJsonObject{{"role", "user"}, {"content", "hi"}}}, {}, {.on_token = {}, .on_tool_calls = {},
                  .on_done = [&, next](const ChatStats&) { std::println("[error] on_done - BAD"); ++failures; next(); },
                  .on_error = [&, next](const QString& e) { std::println("[error] on_error('{}')", e.toStdString()); next(); }}, o); });

    std::size_t i = 0;
    std::function<void()> run = [&]() {
        if (i >= steps.size()) { std::println("{}", failures == 0 ? "ALL OK" : "FAILURES"); app.exit(failures == 0 ? 0 : 1); return; }
        steps[i++](run);
    };
    QTimer::singleShot(0, run);
    return app.exec();
}
