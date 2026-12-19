// anthropic_wire.h: ollama messages+tools -> Messages API body, and the SSE stream -> tokens / tool calls / usage,
// with the byte stream cut at arbitrary points. Offline. Build+run: tests/run_tests.sh
#include "../src/anthropic_wire.h"

#include <cstdlib>
#include <print>

using namespace rc::chat::anthropic;

namespace
{
QJsonObject m(const char* role, const QString& content) { return {{"role", role}, {"content", content}}; }
QJsonObject call(const char* name, QJsonObject args) { return {{"function", QJsonObject{{"name", name}, {"arguments", args}}}}; }
}   // namespace

int main()
{
    int checks = 0;
    auto ok = [&](bool c, const char* what) { ++checks; if (not c) { std::println("FAIL: {}", what); std::exit(1); } };

    // ---- request translation ----
    const QJsonArray tools{QJsonObject{{"type", "function"}, {"function", QJsonObject{{"name", "cross_door"}, {"description", "Cross a door."},
        {"parameters", QJsonObject{{"type", "object"}, {"properties", QJsonObject{{"door", QJsonObject{{"type", "string"}}}}}}}}}}};
    {
        QJsonArray msgs{m("system", "RULES"), m("system", "SKILLS"), m("user", "go"),
                        QJsonObject{{"role", "assistant"}, {"content", ""}, {"tool_calls", QJsonArray{call("cross_door", {{"door", "d1"}}), call("robot_status", {})}}},
                        m("tool", "crossed"), m("tool", "status ok"), m("tool", "extra for the last result"),
                        m("assistant", "done"), m("user", "again"), m("system", "STATE: room_1")};
        const auto b = build_request(msgs, tools, {.model = "claude-sonnet-5-5", .max_tokens = 1234, .effort = "low"});
        ok(b.value("model").toString() == "claude-sonnet-5-5" and b.value("max_tokens").toInt() == 1234 and b.value("stream").toBool(), "model/max_tokens/stream");
        ok(b.value("output_config").toObject().value("effort").toString() == "low", "effort");
        ok(b.value("cache_control").toObject().value("type").toString() == "ephemeral", "top-level cache_control");
        ok(not b.contains("thinking") and not b.contains("temperature") and not b.contains("top_p"), "no thinking/temperature/top_p");
        const auto sys = b.value("system").toArray();
        ok(sys.size() == 1 and sys[0].toObject().value("text").toString() == "RULES\n\nSKILLS", "leading system messages joined");
        ok(sys[0].toObject().contains("cache_control"), "system breakpoint");
        const auto o = b.value("messages").toArray();
        ok(o.size() == 6, "message count (user, assistant+tool_use, user results, assistant, user, mid-list system)");
        ok(o[0].toObject().value("content").toString() == "go", "plain user stays a string");
        const auto a = o[1].toObject().value("content").toArray();
        ok(a.size() == 2 and a[0].toObject().value("type").toString() == "tool_use" and a[0].toObject().value("id").toString() == "toolu_0000"
           and a[1].toObject().value("id").toString() == "toolu_0001", "tool_use blocks with generated ids, empty text dropped");
        ok(a[0].toObject().value("input").toObject().value("door").toString() == "d1", "arguments -> input object");
        const auto r = o[2].toObject().value("content").toArray();
        ok(o[2].toObject().value("role").toString() == "user" and r.size() == 2, "results ride in one user turn");
        ok(r[0].toObject().value("tool_use_id").toString() == "toolu_0000" and r[1].toObject().value("tool_use_id").toString() == "toolu_0001", "result ids in order");
        ok(r[1].toObject().value("content").toString() == "status ok\nextra for the last result", "orphan tool message merged, no orphan tool_result");
        ok(o[3].toObject().value("role").toString() == "assistant" and o[3].toObject().value("content").toArray()[0].toObject().value("text").toString() == "done", "assistant text as a text block");
        ok(o[5].toObject().value("role").toString() == "system" and o[5].toObject().value("content").toString() == "STATE: room_1", "trailing STATE stays a system entry");
        const auto t = b.value("tools").toArray();
        ok(t.size() == 1 and t[0].toObject().value("name").toString() == "cross_door" and t[0].toObject().contains("input_schema")
           and not t[0].toObject().contains("parameters"), "tool schema renamed");
        ok(b.value("tool_choice").toObject().value("type").toString() == "auto", "tool_choice auto");
    }
    {   // tool result followed by a user message: results first, then the text, ONE user turn
        QJsonArray msgs{m("user", "go"), QJsonObject{{"role", "assistant"}, {"content", "ok"}, {"tool_calls", QJsonArray{call("x", {})}}},
                        m("tool", "r"), m("user", "next")};
        const auto o = build_request(msgs, {}, {}).value("messages").toArray();
        ok(o.size() == 3, "results merge into the next user turn");
        const auto c = o[2].toObject().value("content").toArray();
        ok(c.size() == 2 and c[0].toObject().value("type").toString() == "tool_result" and c[1].toObject().value("text").toString() == "next", "result then text");
        ok(o[1].toObject().value("content").toArray()[0].toObject().value("type").toString() == "text", "assistant text kept before tool_use");
    }
    {   // live 12-20: a look() tool message's picture must reach Claude inside the tool_result (it was dropped)
        QJsonObject t = m("tool", "OK: image attached — front camera");
        t["images"] = QJsonArray{"QUJD"};
        QJsonArray msgs{m("user", "what is in front?"), QJsonObject{{"role", "assistant"}, {"content", ""}, {"tool_calls", QJsonArray{call("look", {})}}},
                        t, m("tool", "a later note")};
        const auto o = build_request(msgs, {}, {}).value("messages").toArray();
        const auto r = o[2].toObject().value("content").toArray();
        ok(r.size() == 1 and r[0].toObject().value("type").toString() == "tool_result", "one tool_result for the look");
        const auto c = r[0].toObject().value("content").toArray();
        ok(c.size() == 3 and c[0].toObject().value("text").toString() == "OK: image attached — front camera"
           and c[1].toObject().value("type").toString() == "image"
           and c[1].toObject().value("source").toObject().value("data").toString() == "QUJD", "tool_result carries text then the image block");
        ok(c[2].toObject().value("text").toString() == "a later note", "orphan text after an image result appends a text block");
    }
    {   // images: base64 jpeg image blocks BEFORE the text; no system / tools => keys absent
        QJsonObject u = m("user", "what is this?");
        u["images"] = QJsonArray{"QUJD", "REVG"};
        const auto b = build_request(QJsonArray{u}, {}, {.effort = ""});
        ok(not b.contains("system") and not b.contains("tools") and not b.contains("output_config"), "optional keys absent");
        const auto c = b.value("messages").toArray()[0].toObject().value("content").toArray();
        ok(c.size() == 3 and c[0].toObject().value("type").toString() == "image" and c[1].toObject().value("type").toString() == "image"
           and c[2].toObject().value("text").toString() == "what is this?", "images before text");
        const auto src = c[0].toObject().value("source").toObject();
        ok(src.value("type").toString() == "base64" and src.value("media_type").toString() == "image/jpeg" and src.value("data").toString() == "QUJD", "image source");
    }
    {   // arguments as a JSON string (some ollama shapes)
        QJsonObject a{{"role", "assistant"}, {"content", ""}, {"tool_calls", QJsonArray{QJsonObject{{"function", QJsonObject{{"name", "f"}, {"arguments", "{\"k\":1}"}}}}}}};
        const auto o = build_request(QJsonArray{m("user", "u"), a}, {}, {}).value("messages").toArray();
        ok(o[1].toObject().value("content").toArray()[0].toObject().value("input").toObject().value("k").toInt() == 1, "string arguments parsed");
    }

    // ---- SSE ----
    const std::string sse =
        "event: message_start\r\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":5,\"output_tokens\":1}}}\r\n\r\n"
        ": a comment\n\n"
        "event: ping\ndata: {\"type\":\"ping\"}\n\n"
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hola \"}}\n\n"
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"mundo \\u00f1\\u00e1\"}}\n\n"
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_x\",\"name\":\"cross_door\",\"input\":{}}}\n\n"
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}}\n\n"
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"do\"}}\n\n"
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"or\\\": \\\"d1\\\"}\"}}\n\n"
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n"
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_y\",\"name\":\"robot_status\",\"input\":{}}}\n\n"
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n"
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":42}}\n\n"
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    const auto run = [&](std::size_t step)
    {
        SseStream st;
        QString text;
        int done = 0, activity = 0;
        const auto take = [&](const std::vector<SseStream::Event>& evs)
        {
            for (const auto& e : evs)
            {
                if (e.kind == SseStream::Event::Kind::text) text += e.text;
                else if (e.kind == SseStream::Event::Kind::done) ++done;
                else if (e.kind == SseStream::Event::Kind::activity) ++activity;
                else ok(false, "unexpected error event");
            }
        };
        for (std::size_t i = 0; i < sse.size(); i += step) take(st.feed(std::string_view(sse).substr(i, step)));
        take(st.flush());
        ok(text == QString::fromUtf8("Hola mundo ñá"), "text deltas (utf-8 intact)");
        ok(done == 1 and st.done(), "one done");
        ok(activity == 3, "activity per content block");
        ok(st.tool_calls().size() == 2, "two tool calls");
        const auto c0 = st.tool_calls()[0].toObject().value("function").toObject();
        ok(c0.value("name").toString() == "cross_door" and c0.value("arguments").toObject().value("door").toString() == "d1", "accumulated input_json_delta");
        ok(st.tool_calls()[1].toObject().value("function").toObject().value("arguments").toObject().isEmpty(), "no input -> {}");
        ok(st.prompt_tokens() == 117 and st.output_tokens() == 42 and st.stop_reason() == "tool_use", "usage + stop_reason");
    };
    for (std::size_t step : {sse.size(), std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{7}, std::size_t{13}, std::size_t{64}}) run(step);
    {   // final event without its blank line: flush() dispatches it
        SseStream st;
        auto evs = st.feed("data: {\"type\":\"message_stop\"}");
        ok(evs.empty() and not st.done(), "incomplete event waits");
        evs = st.flush();
        ok(evs.size() == 1 and st.done(), "flush completes it");
    }
    {   // error event, and refusal visibility
        SseStream st;
        auto evs = st.feed("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}\n\n");
        ok(evs.size() == 1 and evs[0].kind == SseStream::Event::Kind::error and evs[0].text == "overloaded_error: Overloaded", "error event");
        SseStream r;
        evs = r.feed("data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":3}}\n\n");
        ok(evs.size() == 1 and evs[0].text == "<stop_reason refusal>", "refusal shows in the text");
    }
    ok(error_message("{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"bad\"}}") == "authentication_error: bad", "http error body");
    ok(error_message("not json").isEmpty(), "non-json error body");

    std::println("test_anthropic_wire: {} checks OK", checks);
}
