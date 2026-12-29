#pragma once
/*
 * anthropic_wire.h — the PURE half of the Claude backend (Qt Core only, no network): ollama-shaped messages/tools →
 * a Messages API request body, and the server-sent-event stream → tokens, ollama-shaped tool calls and usage.
 * Testable offline (tests/test_anthropic_wire.cpp); claude_client.cpp adds the transport and the credentials.
 *
 * The request translation mirrors tests/check_llm_tools.py anthropic_request() rule for rule, so what the eval
 * measured is what the agent sends:
 *   · system messages BEFORE the first user/assistant turn → top-level `system` (joined, one cached block);
 *     a later one (the trailing STATE, which the agent sends last) stays a {"role":"system"} entry;
 *   · assistant tool_calls → tool_use blocks with generated ids toolu_0000, toolu_0001, …; the `tool` messages that
 *     follow become tool_result blocks riding in the next user turn; a `tool` message with no tool_call of its own
 *     (robot_status after move_relative) is appended to the previous result (no orphan tool_result is ever sent);
 *   · `images` (base64 jpeg) → image blocks BEFORE the text of that user message.
 * No `thinking`, no temperature/top_p: current Claude models reject them.
 */

#include <cstdint>
#include <string>
#include <map>
#include <string_view>
#include <vector>

#include <QByteArray>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>

namespace rc::chat::anthropic
{

struct RequestParams
{
    QString model = "claude-sonnet-5-5";
    int max_tokens = 4096;
    QString effort = "low";   ///< output_config.effort; empty = not sent
};

/// An assistant tool call's arguments as the JSON object tool_use.input needs (ollama may carry a JSON string).
inline QJsonObject tool_arguments(const QJsonValue& v)
{
    if (v.isObject()) return v.toObject();
    if (v.isString())
        if (const auto d = QJsonDocument::fromJson(v.toString().toUtf8()); d.isObject()) return d.object();
    return {};
}

inline QJsonArray user_blocks(const QJsonObject& m, const QString& text)
{
    QJsonArray blocks;
    for (const auto& im : m.value("images").toArray())
        blocks.append(QJsonObject{{"type", "image"},
                                  {"source", QJsonObject{{"type", "base64"}, {"media_type", "image/jpeg"}, {"data", im.toString()}}}});
    if (not text.isEmpty() or blocks.isEmpty()) blocks.append(QJsonObject{{"type", "text"}, {"text", text}});
    return blocks;
}

inline QJsonObject build_request(const QJsonArray& messages, const QJsonArray& tools, const RequestParams& p)
{
    QStringList system;
    QJsonArray out;
    QJsonArray pending;                 // tool_result blocks waiting for the next user message
    std::vector<QString> last_ids;      // ids of the last assistant turn's tool_calls not yet answered
    int n_id = 0;
    const auto flush_pending = [&]() { if (not pending.isEmpty()) { out.append(QJsonObject{{"role", "user"}, {"content", pending}}); pending = {}; } };

    for (const auto& mv : messages)
    {
        const QJsonObject m = mv.toObject();
        const QString role = m.value("role").toString();
        const QString content = m.value("content").toString();
        if (role == "system" and out.isEmpty() and pending.isEmpty())
        {
            system << content;
        }
        else if (role == "tool")
        {
            // A tool message may carry pictures (look(): the camera frame). Live 12-20: they were DROPPED here, so Claude read
            // "OK: image attached" with no image and said it could not tell. A tool_result's content may hold image blocks:
            // text first, then the images, as a block array; a text-only result stays a plain string.
            const bool has_images = not m.value("images").toArray().isEmpty();
            const auto result_blocks = [&](const QString& text) {
                QJsonArray b{QJsonObject{{"type", "text"}, {"text", text}}};
                for (const auto& im : m.value("images").toArray())
                    b.append(QJsonObject{{"type", "image"},
                                         {"source", QJsonObject{{"type", "base64"}, {"media_type", "image/jpeg"}, {"data", im.toString()}}}});
                return b;
            };
            if (not last_ids.empty())
            {
                pending.append(QJsonObject{{"type", "tool_result"}, {"tool_use_id", last_ids.front()},
                                           {"content", has_images ? QJsonValue(result_blocks(content)) : QJsonValue(content)}});
                last_ids.erase(last_ids.begin());
            }
            else if (not pending.isEmpty())   // orphan: same result block
            {
                QJsonObject last = pending.last().toObject();
                const QJsonValue prev = last.value("content");
                if (has_images or prev.isArray())
                {
                    QJsonArray merged = prev.isArray() ? prev.toArray() : QJsonArray{QJsonObject{{"type", "text"}, {"text", prev.toString()}}};
                    for (const auto& b : result_blocks(content)) merged.append(b);
                    last.insert("content", merged);
                }
                else
                    last.insert("content", prev.toString() + "\n" + content);
                pending.replace(pending.size() - 1, last);
            }
        }
        else
        {
            if (not pending.isEmpty() and role != "assistant")
            {
                QJsonArray blocks = pending;
                pending = {};
                if (role == "user")
                {
                    for (const auto& b : user_blocks(m, content))
                        if (b.toObject().value("type").toString() != "text" or not content.isEmpty()) blocks.append(b);
                    out.append(QJsonObject{{"role", "user"}, {"content", blocks}});
                    continue;
                }
                out.append(QJsonObject{{"role", "user"}, {"content", blocks}});
            }
            else if (not pending.isEmpty())
            {
                flush_pending();
            }
            if (role == "assistant")
            {
                QJsonArray blocks;
                if (not content.trimmed().isEmpty()) blocks.append(QJsonObject{{"type", "text"}, {"text", content}});
                last_ids.clear();
                for (const auto& cv : m.value("tool_calls").toArray())
                {
                    const QJsonObject fn = cv.toObject().value("function").toObject();
                    const QString id = QStringLiteral("toolu_%1").arg(n_id++, 4, 10, QChar('0'));
                    last_ids.push_back(id);
                    blocks.append(QJsonObject{{"type", "tool_use"}, {"id", id}, {"name", fn.value("name").toString()},
                                              {"input", tool_arguments(fn.value("arguments"))}});
                }
                out.append(QJsonObject{{"role", "assistant"}, {"content", blocks.isEmpty() ? QJsonValue(content) : QJsonValue(blocks)}});
            }
            else if (role == "user" and not m.value("images").toArray().isEmpty())
            {
                out.append(QJsonObject{{"role", "user"}, {"content", user_blocks(m, content)}});
            }
            else
            {
                out.append(QJsonObject{{"role", role}, {"content", content}});
            }
        }
    }
    flush_pending();

    QJsonObject body{{"model", p.model}, {"max_tokens", p.max_tokens}, {"stream", true},
                     {"cache_control", QJsonObject{{"type", "ephemeral"}}},   // top-level: caches the last block
                     {"messages", out}};
    if (not p.effort.isEmpty()) body.insert("output_config", QJsonObject{{"effort", p.effort}});
    if (not system.isEmpty())   // an explicit breakpoint keeps tools+system cached while the trailing STATE changes
        body.insert("system", QJsonArray{QJsonObject{{"type", "text"}, {"text", system.join("\n\n")},
                                                     {"cache_control", QJsonObject{{"type", "ephemeral"}}}}});
    if (not tools.isEmpty())
    {
        QJsonArray ts;
        for (const auto& tv : tools)
        {
            const QJsonObject f = tv.toObject().value("function").toObject();
            ts.append(QJsonObject{{"name", f.value("name")}, {"description", f.value("description").toString()},
                                  {"input_schema", f.value("parameters")}});
        }
        body.insert("tools", ts);
        body.insert("tool_choice", QJsonObject{{"type", "auto"}});
    }
    return body;
}

/// Server-sent events → what the agent consumes. feed() takes the network's chunks cut ANYWHERE (mid-line, mid-UTF-8).
class SseStream
{
public:
    struct Event
    {
        enum class Kind { text, activity, error, done } kind = Kind::text;
        QString text;   ///< the token, or the error message
    };

    std::vector<Event> feed(std::string_view chunk)
    {
        buf_.append(chunk.data(), chunk.size());
        std::vector<Event> evs;
        std::size_t pos = 0;
        for (std::size_t nl; (nl = buf_.find('\n', pos)) != std::string::npos; pos = nl + 1)
        {
            std::string line = buf_.substr(pos, nl - pos);
            if (not line.empty() and line.back() == '\r') line.pop_back();
            on_line(line, evs);
        }
        buf_.erase(0, pos);
        return evs;
    }

    /// End of the transport: a last event without its blank line is still dispatched.
    std::vector<Event> flush()
    {
        std::vector<Event> evs;
        if (not buf_.empty()) { std::string l = std::move(buf_); buf_.clear(); on_line(l, evs); }
        dispatch(evs);
        return evs;
    }

    [[nodiscard]] const QJsonArray& tool_calls() const { return calls_; }
    [[nodiscard]] bool done() const { return done_; }
    [[nodiscard]] std::int64_t prompt_tokens() const { return input_ + cache_read_ + cache_write_; }
    [[nodiscard]] std::int64_t output_tokens() const { return output_; }
    [[nodiscard]] const QString& stop_reason() const { return stop_reason_; }

private:
    void on_line(const std::string& line, std::vector<Event>& evs)
    {
        if (line.empty()) { dispatch(evs); return; }
        if (line.front() == ':') return;   // comment
        if (line.starts_with("data:"))
        {
            std::string_view v(line); v.remove_prefix(5);
            if (not v.empty() and v.front() == ' ') v.remove_prefix(1);
            if (not data_.empty()) data_ += '\n';
            data_.append(v);
        }
        // `event:` lines are redundant: every data object carries its own "type".
    }

    void dispatch(std::vector<Event>& evs)
    {
        if (data_.empty()) return;
        const auto doc = QJsonDocument::fromJson(QByteArray::fromStdString(data_));
        data_.clear();
        if (not doc.isObject()) return;
        const QJsonObject o = doc.object();
        const QString type = o.value("type").toString();
        const int idx = o.value("index").toInt(-1);
        if (type == "message_start")
        {
            const QJsonObject u = o.value("message").toObject().value("usage").toObject();
            input_ = u.value("input_tokens").toInteger();
            cache_read_ = u.value("cache_read_input_tokens").toInteger();
            cache_write_ = u.value("cache_creation_input_tokens").toInteger();
            output_ = u.value("output_tokens").toInteger();
        }
        else if (type == "content_block_start")
        {
            const QJsonObject b = o.value("content_block").toObject();
            evs.push_back({Event::Kind::activity, b.value("type").toString()});   // a text or tool_use block began
            blocks_[idx] = Block{b.value("type").toString(), b.value("name").toString(), {}};
        }
        else if (type == "content_block_delta")
        {
            const QJsonObject d = o.value("delta").toObject();
            const QString dt = d.value("type").toString();
            if (dt == "text_delta")
            {
                if (const QString t = d.value("text").toString(); not t.isEmpty()) evs.push_back({Event::Kind::text, t});
            }
            else if (dt == "input_json_delta")
                blocks_[idx].json += d.value("partial_json").toString().toStdString();
        }
        else if (type == "content_block_stop")
        {
            if (const auto it = blocks_.find(idx); it != blocks_.end() and it->second.type == "tool_use")
            {
                const auto d = QJsonDocument::fromJson(QByteArray::fromStdString(it->second.json));
                calls_.append(QJsonObject{{"function", QJsonObject{{"name", it->second.name},
                                                                   {"arguments", d.isObject() ? d.object() : QJsonObject{}}}}});
            }
        }
        else if (type == "message_delta")
        {
            const QJsonObject u = o.value("usage").toObject();
            if (u.contains("output_tokens")) output_ = u.value("output_tokens").toInteger();
            if (const QString sr = o.value("delta").toObject().value("stop_reason").toString(); not sr.isEmpty())
            {
                stop_reason_ = sr;
                // like the eval: a refusal or a cut answer is visible in the text, never silent
                if (sr == "refusal" or sr == "max_tokens") evs.push_back({Event::Kind::text, QStringLiteral("<stop_reason %1>").arg(sr)});
            }
        }
        else if (type == "message_stop")
        {
            done_ = true;
            evs.push_back({Event::Kind::done, {}});
        }
        else if (type == "error")
        {
            const QJsonObject e = o.value("error").toObject();
            evs.push_back({Event::Kind::error, e.value("type").toString() + ": " + e.value("message").toString()});
        }
    }

    struct Block { QString type; QString name; std::string json; };
    std::string buf_, data_;
    std::map<int, Block> blocks_;
    QJsonArray calls_;
    std::int64_t input_ = 0, cache_read_ = 0, cache_write_ = 0, output_ = 0;
    QString stop_reason_;
    bool done_ = false;
};

/// The message of an API error body ({"type":"error","error":{"type","message"}}); empty when it is not one.
inline QString error_message(const QByteArray& body)
{
    const auto d = QJsonDocument::fromJson(body);
    if (not d.isObject()) return {};
    const QJsonObject e = d.object().value("error").toObject();
    if (e.isEmpty()) return {};
    return e.value("type").toString() + ": " + e.value("message").toString();
}

}   // namespace rc::chat::anthropic
