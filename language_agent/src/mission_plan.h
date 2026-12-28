#pragma once
/*
 * mission_plan.h — the model writes a mission; these are the pure helpers around it (2026-10-23). Tested in
 * tests/test_mission_plan.cpp.
 *
 *   parse_planned   text or JSON → a validated Mission, or ONE line the planner can act on.
 *   unknown_name    the first node / passage the mission names that the graph does not have — checked before sending,
 *                   so a typo comes back to the model instead of failing on the robot.
 *   progress_lines  the fixed one-line messages for every step-state change between two snapshots.
 *   new_reports     the text of each `report` step that has just run, for the reply.
 *   planner_request   the planner's user message: the person's VERBATIM words, then the chat's request if it differs.
 *   strip_fence / planned_ask / check_planned   the planner reply → `ask:` question, or a card-ready mission.
 *   card_still_valid  the yes to a mission card must be the person's very next message.
 *   plan_still_wanted a planner reply is discarded once the person has spoken again.
 *   WakeQueue / *_wake  a robot event (report, failure, completion) for the model, held until it is idle.
 *   fix_still_open    how long a failure's wake may still stamp a planned mission as its fix.
 *   allowed_in_wake   the tools a robot event's turn may offer and run (look, stop, propose — never act).
 *   mission_refused_note  a mission the controller refused before its first step: the only line the person gets.
 */

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../common/mission/mission_ir.h"
#include "../../common/mission/mission_json.h"
#include "../../common/mission/mission_progress.h"
#include "../../common/mission/mission_text.h"
#include "command_gate.h"
#include "name_norm.h"
#include "../../common/preferences/place_preferences.h"

namespace rc::chat
{

/// `{…}` is the JSON form, anything else the DSL; either way the mission is validated. The error is one line.
[[nodiscard]] inline std::expected<rc::mission::Mission, std::string> parse_planned(std::string_view text)
{
    const auto first = text.find_first_not_of(" \t\r\n");
    const bool json = first != std::string_view::npos and text[first] == '{';
    auto m = json ? rc::mission::decode_json(text) : rc::mission::parse_text(text);
    if (not m.has_value()) return std::unexpected(m.error().message());
    if (const auto bad = rc::mission::validate(*m); bad.has_value()) return std::unexpected(bad->message());
    return *std::move(m);
}

namespace mission_plan_detail
{
using rc::mission::Mission;
using rc::mission::Pred;
using rc::mission::Ref;
using rc::mission::Step;

inline const Step* find_step(const std::vector<Step>& list, std::string_view id)
{
    for (const auto& s : list)
    {
        if (s.id == id) return &s;
        if (const Step* c = find_step(s.steps, id)) return c;
    }
    return nullptr;
}

/// 1-based position of the top-level step that holds step `id` ("2.1" → 2).
inline int top_index(std::string_view id)
{
    int n = 0;
    for (const char c : id.substr(0, id.find('.')))
    {
        if (c < '0' or c > '9') return 0;
        n = n * 10 + (c - '0');
    }
    return n;
}

/// The line's name for a step: a `say` shows its text verbatim, anything else its label ("1:cross door_1").
inline std::string name_of(const Step& s)
{
    if (s.op == "say")
        if (const auto t = s.string("text")) return *t;
    return rc::mission::Interpreter::label(s);
}

inline std::string name_of(const Mission& m, std::string_view id)
{
    const Step* s = find_step(m.steps, id);
    return s ? name_of(*s) : std::string(id);
}

inline std::optional<std::string> unknown_in_ref(const Ref& r, const std::function<bool(std::string_view)>& exists)
{
    if ((r.kind == Ref::Kind::Node or r.kind == Ref::Kind::Passage) and not exists(r.name)) return r.name;
    // a passage's face is named by the room it shows in (passage:NAME@ROOM): that room is a name too
    if (r.kind == Ref::Kind::Passage and not r.from.empty() and not exists(r.from)) return r.from;
    return std::nullopt;
}

/// The object classes `seen(<class>)` may name: the subtypes the concept agents publish (find_objects' list).
inline constexpr std::string_view kSeenClasses[] = {"chair", "table", "bottle", "cabinet", "refrigerator", "hood",
                                                    "nightstand", "bed", "toilet", "person"};
inline bool seen_class(std::string_view n) { return std::ranges::contains(kSeenClasses, n); }
/// A node name's class: "chair_34" → "chair" (a trailing _<digits> dropped); a name without one is its own class.
inline std::string_view class_of(std::string_view n)
{
    const auto u = n.rfind('_');
    if (u == std::string_view::npos or u + 1 == n.size()) return n;
    const bool digits = std::ranges::all_of(n.substr(u + 1), [](char c) { return c >= '0' and c <= '9'; });
    return digits ? n.substr(0, u) : n;
}

/// The first `seen(X)` whose X is neither a class the robot recognises nor a live node.
inline std::optional<std::string> unrecognised_seen(const std::vector<Step>& list,
                                                    const std::function<bool(std::string_view)>& exists)
{
    for (const auto& s : list)
    {
        for (const auto& [key, v] : s.args)
            if (const Pred* p = std::get_if<Pred>(&v); p != nullptr and p->name == "seen")
                if (const auto w = p->refs.find("what"); w != p->refs.end() and w->second.kind == Ref::Kind::Node
                                                          and not seen_class(w->second.name)
                                                          and not (exists(w->second.name) and seen_class(class_of(w->second.name))))
                    return w->second.name;
        if (auto u = unrecognised_seen(s.steps, exists)) return u;
    }
    return std::nullopt;
}

/// True when step `id` lies inside a `watch`'s reaction body (its report is the watch's to tell, once per firing).
inline bool inside_watch(const std::vector<Step>& steps, std::string_view id)
{
    for (std::size_t dot = id.find('.'); dot != std::string_view::npos; dot = id.find('.', dot + 1))
        if (const Step* a = find_step(steps, id.substr(0, dot)); a != nullptr and a->op == "watch") return true;
    return false;
}

inline std::optional<std::string> unknown_in(const std::vector<Step>& list,
                                             const std::function<bool(std::string_view)>& exists)
{
    for (const auto& s : list)
    {
        // `expect=ROOM` is a String field, not a Ref, but it names a room all the same ($NAME is a bound room: skipped)
        if (const auto e = s.string("expect"); e.has_value() and not e->starts_with('$') and not exists(*e)) return *e;
        for (const auto& [key, v] : s.args)
        {
            if (const Ref* r = std::get_if<Ref>(&v))
            {
                if (auto u = unknown_in_ref(*r, exists)) return u;
            }
            else if (const Pred* p = std::get_if<Pred>(&v))
                for (const auto& [pk, pr] : p->refs)
                {
                    if (p->name == "seen" and seen_class(pr.name)) continue;   // a class, not a node (unrecognised_seen)
                    if (auto u = unknown_in_ref(pr, exists)) return u;
                }
        }
        if (auto u = unknown_in(s.steps, exists)) return u;
    }
    return std::nullopt;
}

}   // namespace mission_plan_detail

/// An object only the long-term memory has: its last pose, and the steps that bring it into view from here (built in
/// code by remembered_goto.h view_steps: turn to it and wait in the robot's own room, else go_to its pose).
struct RememberedPlace
{
    rc::mission::Pose pose;
    std::vector<std::string> view_steps;
};
/// nullopt for anything that is not an object only the long-term memory has.
using RememberedLookup = std::function<std::optional<RememberedPlace>(std::string_view)>;

namespace mission_plan_detail
{
/// What the run has done so far that can bring a remembered object into view: go_to poses (by room), a turn, a wait.
struct ViewSoFar
{
    std::vector<std::string> go_to_rooms;
    bool turned = false;   ///< a `move` with turn_deg
    bool waited = false;   ///< a `wait` AFTER that turn (the tracker needs frames of it to bring it back)
};

/// The first `approach` of a REMEMBERED object (one the live graph does not have: it offers no approach until it is seen
/// again) not reached the way the missions skill says: brought into view earlier in the run order — a `go_to pose:` in
/// its room, or a turn then a wait — and on_fail=skip so a chair that has gone does not abort the mission. The error
/// names the exact lines to write. `seen` accumulates in run order (a body runs where it stands).
inline std::optional<std::string> remembered_unreached(const std::vector<Step>& list, const RememberedLookup& remembered,
                                                       ViewSoFar& seen)
{
    for (const auto& s : list)
    {
        if (s.op == "go_to")
            if (const auto r = s.ref("to"); r.has_value() and r->kind == Ref::Kind::Pose) seen.go_to_rooms.push_back(r->pose.room);
        if (s.op == "move" and s.has("turn_deg")) { seen.turned = true; seen.waited = false; }
        if (s.op == "wait" and seen.turned) seen.waited = true;
        if (s.op == "approach")
            if (const auto r = s.ref("object"); r.has_value() and r->kind == Ref::Kind::Node)
                if (const auto p = remembered(r->name); p.has_value())
                {
                    const bool in_view = std::ranges::contains(seen.go_to_rooms, p->pose.room) or seen.waited;
                    if (not in_view or s.on_fail.kind != rc::mission::OnFail::Kind::Skip)
                    {
                        std::string lines;
                        for (const auto& v : p->view_steps) lines += (lines.empty() ? "`" : "`, then `") + v;
                        return std::format("'{0}' is remembered, NOT perceived now, so it offers no approach until it is "
                                           "seen again: put {1}` before it and write `approach {0} on_fail=skip`",
                                           r->name, lines.empty() ? std::string("`go_to its pose") : lines);
                    }
                }
        if (auto e = remembered_unreached(s.steps, remembered, seen)) return e;
    }
    return std::nullopt;
}

inline const rc::mission::Interpreter::StepView* view_of(const rc::mission::Progress& p, std::string_view id)
{
    const auto it = std::ranges::find(p.steps, id, &rc::mission::Interpreter::StepView::id);
    return it == p.steps.end() ? nullptr : &*it;
}

/// "paused|2" → "2"; empty when the mission is not paused.
inline std::string paused_at(const rc::mission::Progress& p)
{
    return p.status.starts_with("paused|") ? p.status.substr(7) : std::string{};
}
}   // namespace mission_plan_detail

/// The first Node or Passage name the mission uses that `exists` refuses (op args, predicate refs, a passage's
/// `@ROOM` and `expect=ROOM`, recursively). Var, Anchor and Pose refs are not names in the graph and are skipped.
[[nodiscard]] inline std::optional<std::string> unknown_name(const rc::mission::Mission& m,
                                                             const std::function<bool(std::string_view)>& exists)
{
    return mission_plan_detail::unknown_in(m.steps, exists);
}

/// The planner's reply without its code fence: models copy the skill's ``` examples (qwen3.8 fenced ~50% of its
/// replies, eval 2026-10-23). The inside of the FIRST fenced block (any language tag; to the end if it is never
/// closed), else the whole reply; trimmed either way. Same rule as tests/check_llm_missions.py's unfence(), so the
/// eval measures what runs: text outside a fence is the model chatting, never part of the mission.
[[nodiscard]] inline std::string_view strip_fence(std::string_view s)
{
    const auto trim = [](std::string_view t)
    {
        const auto a = t.find_first_not_of(" \t\r\n");
        if (a == std::string_view::npos) return std::string_view{};
        return t.substr(a, t.find_last_not_of(" \t\r\n") - a + 1);
    };
    const auto open = s.find("```");
    if (open == std::string_view::npos) return trim(s);
    std::string_view rest = s.substr(open + 3);
    const auto tag = rest.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-");
    if (tag == std::string_view::npos) return {};          // "```json" and nothing else
    if (rest[tag] == '\n') rest.remove_prefix(tag + 1);    // the fence line, with its language tag
    return trim(rest.substr(0, rest.find("```")));
}

/// The planner's user message. ★ The person's VERBATIM words lead (live 2026-10-24: the chat summarised "…, tell me
/// what objects are there, then cross back" without the report, and the mission had no `report` step); the chat's
/// plan_mission request follows only when it says something else, labelled neutrally: it may be a lossy summary of
/// the words, or the request itself when the words are the person's answer to the planner's `ask:` ("door_1"). A plan asked for in a robot event's turn (a failure's fix) has no words of the person behind it: the
/// last ones were about the old mission, so the request alone goes. tests/check_llm_missions.py sends the same layout.
[[nodiscard]] inline std::string planner_request(std::string_view said, std::string_view request, bool from_wake)
{
    const auto trim = [](std::string_view t)
    {
        const auto a = t.find_first_not_of(" \t\r\n");
        return a == std::string_view::npos ? std::string_view{} : t.substr(a, t.find_last_not_of(" \t\r\n") - a + 1);
    };
    if (from_wake or trim(said).empty()) return std::string(trim(request));
    // ★ The words go BARE, as they always went: wrapped as `The person said: "…"` gemma4:26b dropped an explore and
    //   invented a room name (mission eval 2026-10-24: 66/72 wrapped, 72/72 bare).
    std::string out(trim(said));
    if (not trim(request).empty() and ascii_lower_trim(std::string(said)) != ascii_lower_trim(std::string(request)))
        out += std::format("\n\n(the chat's request: \"{}\")", trim(request));
    return out;
}

/// `ask: <question>` (any case, fenced or not) → the question; nullopt for anything else.
[[nodiscard]] inline std::optional<std::string> planned_ask(std::string_view reply)
{
    const std::string_view s = strip_fence(reply);
    if (s.size() < 4) return std::nullopt;
    std::string head(s.substr(0, 4));
    std::ranges::transform(head, head.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (head != "ask:") return std::nullopt;
    const std::string_view q = s.substr(4);
    const auto a = q.find_first_not_of(" \t");
    return a == std::string_view::npos ? std::string{} : std::string(q.substr(a));
}

/// `at=18:00` (a bare clock time, as the planner writes it) → `at="2026-11-14T18:00:00+01:00"`, its NEXT occurrence in
/// local time (rc::mission::ground_clock), before the text is parsed: the IR only accepts an absolute `at`, so the
/// controller never guesses a date (tense spec 2026-11-14 §1). Quoted or not; an ISO value and anything that is not a
/// clock time are left as written (validate() then names the bad one).
[[nodiscard]] inline std::string ground_clock_text(std::string_view text, std::int64_t now_ms)
{
    std::string out;
    std::size_t i = 0;
    while (i < text.size())
    {
        const std::size_t k = text.find("at=", i);
        if (k == std::string_view::npos or (k > 0 and text[k - 1] != ' ' and text[k - 1] != '\t'))
        {
            const std::size_t stop = k == std::string_view::npos ? text.size() : k + 3;
            out += text.substr(i, stop - i);
            i = stop;
            continue;
        }
        std::size_t v = k + 3;
        const bool quoted = v < text.size() and text[v] == '"';
        if (quoted) ++v;
        std::size_t e = v;
        while (e < text.size() and text[e] != ' ' and text[e] != '"' and text[e] != '\n' and text[e] != '\r') ++e;
        const auto iso = rc::mission::parse_clock(text.substr(v, e - v)).has_value()
                             ? rc::mission::ground_clock(text.substr(v, e - v), now_ms) : std::nullopt;
        if (not iso.has_value())
        {
            out += text.substr(i, k + 3 - i);
            i = k + 3;
            continue;
        }
        out += text.substr(i, k + 3 - i);
        out += '"' + *iso + '"';
        i = e + (quoted and e < text.size() and text[e] == '"' ? 1 : 0);
    }
    return out;
}

[[nodiscard]] inline std::int64_t wall_now_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

/// A planner reply → the mission language_agent may put on a card: fence stripped, parsed, validated, every name known,
/// and every remembered object reached the missions skill's way (`remembered`, when given: see remembered_unreached).
/// The error is ONE line the planner can act on (it is sent back to it to fix). Live 2026-11-10: the planner wrote a
/// bare `approach chair_34` for a remembered chair; the controller refused it before anything moved.
[[nodiscard]] inline std::expected<rc::mission::Mission, std::string> check_planned(
    std::string_view reply, const std::function<bool(std::string_view)>& exists, const RememberedLookup& remembered = {},
    std::int64_t now_ms = wall_now_ms())
{
    auto m = parse_planned(ground_clock_text(strip_fence(reply), now_ms));
    if (not m.has_value()) return m;
    if (const auto what = mission_plan_detail::unrecognised_seen(m->steps, exists); what.has_value())
        return std::unexpected(std::format("I cannot recognise a {}: seen() takes one of chair, table, bottle, cabinet, "
                                           "refrigerator, hood, nightstand, bed, toilet, person, or an object of the live map",
                                           *what));
    if (const auto bad = unknown_name(*m, exists); bad.has_value())
        return std::unexpected(std::format("unknown name '{}': there is no such door, room or object in the live map now "
                                           "(a room not yet reached is named with cross ... bind=NAME, then $NAME)", *bad));
    if (remembered)
    {
        mission_plan_detail::ViewSoFar seen;
        if (auto e = mission_plan_detail::remembered_unreached(m->steps, remembered, seen); e.has_value())
            return std::unexpected(std::move(*e));
    }
    return m;
}

/// A mission card is answered by the person's NEXT message only: anything typed in between cancels it.
[[nodiscard]] constexpr bool card_still_valid(std::uint64_t card_turn, std::uint64_t user_turn)
{
    return user_turn == card_turn + 1;
}

/// A planner reply is used only while the person has not typed since plan_mission was called (`job_turn` = user_turn_
/// then): a message in between resolves the job as REJECTED, so a late reply never becomes a card.
[[nodiscard]] constexpr bool plan_still_wanted(std::uint64_t job_turn, std::uint64_t user_turn)
{
    return user_turn == job_turn;
}

/// One fixed line per step-state change between two snapshots, oldest first (the order of the steps).
[[nodiscard]] inline std::vector<std::string> progress_lines(const rc::mission::Progress& before,
                                                             const rc::mission::Progress& after,
                                                             const rc::mission::Mission& m)
{
    using namespace mission_plan_detail;
    using SS = rc::mission::Interpreter::StepState;
    const int total = int(m.steps.size());
    std::vector<std::string> out;

    for (const auto& v : after.steps)
    {
        const auto* old = view_of(before, v.id);
        const SS was = old ? old->state : SS::Pending;
        const Step* step = find_step(m.steps, v.id);
        const std::string label = step ? name_of(*step) : v.id;
        if (v.state == SS::Running and was == SS::Running and old and v.attempt > old->attempt)
        {
            const int max = step ? step->on_fail.retries : v.attempt - 1;
            out.push_back(std::format("⟳ retry {}/{} {}{}", v.attempt - 1, max, label,
                                      v.after.empty() ? "" : " (the last try: " + v.after + ")"));
        }
        else if (v.state == SS::Running and was != SS::Running)
            out.push_back(std::format("→ {}/{} {}", top_index(v.id), total, label));
        // Why a running step WAITS (the controller's words): told when it changes, not when the wait ends — the step
        // goes on, and its own ✓/✗/⟳ line follows (chat 2026-11-12: minutes of exploring with no reason given).
        if (v.op == "watch" and step != nullptr)   // each new firing (spec 2026-11-14): "watch seen(chair): chair_51"
            for (std::size_t i = old ? old->fired.size() : 0; i < v.fired.size(); ++i)
                out.push_back(std::format("watch {}: {}", rc::mission::text_detail::pred_text(*step->pred("when")), v.fired[i]));
        if (v.state == SS::Running and not v.note.empty() and (not old or old->note != v.note))
            out.push_back(std::format("… {} waits: {}", label, v.note));
        if (v.state == SS::Satisfied and was != SS::Satisfied)
            out.push_back(std::format("✓ {} ({:.0f} s)", label, v.t1 < v.t0 ? 0.0 : double(v.t1 - v.t0) / 1000.0));
        else if (v.state == SS::Failed and was != SS::Failed)
            out.push_back(std::format("✗ {}: {}", label, v.outcome));
        else if (v.state == SS::Skipped and was != SS::Skipped)   // on_fail=skip: it did not happen, and the person is told
            out.push_back(std::format("↷ skipped: {} ({})", label, v.outcome.empty() ? std::string("failed") : v.outcome));
    }

    const std::string was_paused = paused_at(before), now_paused = paused_at(after);
    if (was_paused.empty() and not now_paused.empty())
        out.push_back(std::format("⏸ paused at {}/{} {}", top_index(now_paused), total, name_of(m, now_paused)));
    else if (not was_paused.empty() and now_paused.empty() and after.status == "in_progress")
        out.push_back(std::format("▶ resumed: {}/{} {} (restarted)", top_index(was_paused), total, name_of(m, was_paused)));
    if (after.status.starts_with("aborted") and not before.status.starts_with("aborted"))
        out.push_back(after.status == "aborted|cancelled" ? std::string("■ mission cancelled")
                                                          : "■ mission aborted: " + after.status.substr(std::min<size_t>(8, after.status.size())));
    return out;
}

/// The `text` of each `report` step that became Running or Satisfied between the snapshots (an instant step is
/// usually seen once, as Satisfied; one seen Running then Satisfied is reported once).
[[nodiscard]] inline std::vector<std::string> new_reports(const rc::mission::Progress& before,
                                                          const rc::mission::Progress& after,
                                                          const rc::mission::Mission& m)
{
    using namespace mission_plan_detail;
    using SS = rc::mission::Interpreter::StepState;
    std::vector<std::string> out;
    for (const auto& v : after.steps)
    {
        if (v.op != "report" or (v.state != SS::Running and v.state != SS::Satisfied)) continue;
        if (inside_watch(m.steps, v.id)) continue;   // new_watch_reports tells it, once per firing
        const auto* old = view_of(before, v.id);
        if (old and (old->state == SS::Running or old->state == SS::Satisfied)) continue;
        if (const Step* s = find_step(m.steps, v.id))
            if (const auto t = s->string("text")) out.push_back(*t);
    }
    return out;
}

/// One firing of a watch whose body reports: the report's text with `$NAME` replaced by the node it fired on.
struct WatchReport
{
    std::string topic, bound;
};

/// For every watch, one entry per node in `after.fired` beyond `before.fired` (in firing order), for each `report`
/// in its body (spec 2026-11-14: the chat is woken per firing, about that object).
[[nodiscard]] inline std::vector<WatchReport> new_watch_reports(const rc::mission::Progress& before,
                                                                const rc::mission::Progress& after,
                                                                const rc::mission::Mission& m)
{
    using namespace mission_plan_detail;
    std::vector<WatchReport> out;
    for (const auto& v : after.steps)
    {
        if (v.op != "watch") continue;
        const Step* w = find_step(m.steps, v.id);
        if (w == nullptr) continue;
        const auto* old = view_of(before, v.id);
        const std::string var = "$" + w->string("each").value_or("");
        std::vector<std::string> texts;
        const auto collect = [&texts](this const auto& self, const std::vector<Step>& list) -> void
        {
            for (const auto& s : list)
            {
                if (s.op == "report")
                    if (const auto t = s.string("text")) texts.push_back(*t);
                self(s.steps);
            }
        };
        collect(w->steps);
        for (std::size_t i = old ? old->fired.size() : 0; i < v.fired.size(); ++i)
            for (std::string t : texts)
            {
                if (var.size() > 1)
                    for (std::size_t at = t.find(var); at != std::string::npos; at = t.find(var, at + v.fired[i].size()))
                        t.replace(at, var.size(), v.fired[i]);
                out.push_back({.topic = std::move(t), .bound = v.fired[i]});
            }
    }
    return out;
}

// ── pause / continue / cancel: the person's fast path, only where it means something (spec §5.6) ───────────────

struct MissionControl
{
    std::string word;    ///< the controller word to send; "" = nothing to send, only the reply
    std::string reply;   ///< the fixed text the chat answers with (no model)
};

/// The op of the innermost Running step ("" when none): what "continue" would act on.
[[nodiscard]] inline std::string running_op(const rc::mission::Progress& p)
{
    std::string op;
    for (const auto& v : p.steps)   // pre-order: the last Running one is the leaf
        if (v.state == rc::mission::Interpreter::StepState::Running) op = v.op;
    return op;
}

/// The person's words + the mission's status (+ its running step's op) → what to do, or nullopt = not about the
/// mission: the message goes on to the normal path. "sigue recto" or "espera, ¿qué ves?" with nothing to pause or
/// unpause is conversation, and the person's working language is Spanish.
///   pause     → `pause` only while in_progress
///   continue  → `unpause` while paused|…; `resume` only while in_progress AND the running step is a `wait`
///   cancel    → `cancel` while in_progress or paused; with nothing running, the fixed "no mission" reply (the
///               phrases are unambiguous)
[[nodiscard]] inline std::optional<MissionControl> mission_control_action(std::string_view text, std::string_view status,
                                                                          std::string_view running)
{
    const std::string t(text);
    const bool paused = status.starts_with("paused|");
    const bool in_progress = status == "in_progress";
    if (is_pause(t) and in_progress) return MissionControl{"pause", "Pausing the mission."};
    if (is_continue(t))
    {
        if (paused) return MissionControl{"unpause", "Continuing the mission: the interrupted step starts again."};
        if (in_progress and running == "wait") return MissionControl{"resume", "Continuing: the mission stops waiting."};
        return std::nullopt;
    }
    if (is_cancel_mission(t))
        return in_progress or paused ? MissionControl{"cancel", "Cancelling the mission. The robot stays where it is."}
                                     : MissionControl{"", "There is no mission to cancel."};
    return std::nullopt;
}

// ── wakes: the robot, not the person, has something to say (spec §5.1 steps 7-8, §5.5) ─────────────────────────

/// Robot events for the model, oldest first. A note waits while the model (or the planner) is busy and is never
/// dropped: the next idle tick takes it. A failure's note carries the key of the mission it failed ("m12") so the
/// mission planned in answer can say what it fixes (Mission::fixes).
struct WakeQueue
{
    void push(std::string note, std::string fixes = {}) { q_.push_back({std::move(note), std::move(fixes)}); }
    [[nodiscard]] std::optional<std::string> pop_if_idle(bool busy)
    {
        if (busy or q_.empty()) return std::nullopt;
        auto [note, fixes] = std::move(q_.front());
        q_.pop_front();
        last_fixes_ = std::move(fixes);
        return note;
    }
    [[nodiscard]] const std::string& last_fixes() const { return last_fixes_; }   ///< of the last popped note
    [[nodiscard]] bool empty() const { return q_.empty(); }
    void clear() { q_.clear(); last_fixes_.clear(); }   ///< a new conversation: its history has no place for them

private:
    std::deque<std::pair<std::string, std::string>> q_;
    std::string last_fixes_;
};

/// The person's messages typed while the model was busy (chat_e2e11: "close the door" arrived 4 s into a mission
/// close-out and was thrown away with "Still answering"). Held in the order typed, never dropped.
struct HeldMessages
{
    void hold(std::string text) { q_.push_back(std::move(text)); }
    [[nodiscard]] bool empty() const { return q_.empty(); }
    [[nodiscard]] std::size_t size() const { return q_.size(); }
    void clear() { q_.clear(); }   ///< a new conversation
    [[nodiscard]] std::optional<std::string> pop() { if (q_.empty()) return std::nullopt; auto t = std::move(q_.front()); q_.pop_front(); return t; }

private:
    std::deque<std::string> q_;
};

/// What the idle model answers next: a held message from the person first, then the oldest robot event.
struct IdleTurn
{
    bool from_person = false;
    std::string text;
};
[[nodiscard]] inline std::optional<IdleTurn> next_idle_turn(HeldMessages& held, WakeQueue& wakes, bool busy)
{
    if (busy) return std::nullopt;
    if (auto t = held.pop()) return IdleTurn{true, std::move(*t)};
    if (auto n = wakes.pop_if_idle(false)) return IdleTurn{false, std::move(*n)};
    return std::nullopt;
}

// ── A mission is never claimed without a card or a sent command (chat_e2e13/14, 2026-11-12/13) ─────────────────────────
// With a long history the 8–12b model says "I will plan a mission…", "It will start when you say yes" or even "I have
// started the mission to cross door_24" without calling plan_mission, or calls it in a follow-up (where calls are
// dropped): the person says yes to a card that does not exist and the robot never moves.

/// A follow-up asked for plan_mission: it only PROPOSES (a card the person must still say yes to), so the reason
/// follow-up calls are dropped ("a second command the person never gave") does not hold. Runs when the call is
/// plan_mission alone, no card or plan is already there, and none ran this way since the person's message.
[[nodiscard]] inline bool followup_plan_runs(const std::vector<std::string>& tool_names, bool card_or_plan_exists,
                                             bool taken_this_turn)
{
    return not tool_names.empty() and not card_or_plan_exists and not taken_this_turn
           and std::ranges::all_of(tool_names, [](const std::string& n) { return n == "plan_mission"; });
}

/// The reply tells the person a mission was (or will be) planned or started, or that an action (approach, go, cross,
/// move, turn) is promised or under way. ⚠ A phrase list, English only: the claim
/// is in the model's free words and there is no structured signal to read instead; a miss only leaves things as they
/// were before this check (the person sees no card), a false hit costs one extra model turn.
[[nodiscard]] inline bool claims_mission(std::string_view reply)
{
    std::string low(reply);
    std::ranges::transform(low, low.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    static constexpr std::string_view kClaims[] = {
        "say yes", "your yes", "your confirmation", "i have planned", "i've planned", "planned a mission",
        "planned the mission", "i have started", "i've started", "started the mission", "mission has started",
        "i will plan", "i'll plan", "i am planning", "i'm planning",
        // any action promised or under way (chat_e2e15: "I will approach door_21 first" with no call)
        "i will approach", "i'll approach", "i am approaching", "i'm approaching", "i am now approaching",
        "i will go ", "i'll go ", "i am going to", "i'm going to", "i am now going", "i am heading", "i'm heading",
        "i will cross", "i'll cross", "i am crossing", "i'm crossing", "i will move", "i'll move", "i am moving",
        "i'm moving", "i will turn", "i'll turn", "i am turning", "i'm turning", "i am currently turning",
        // the fast path's own reply to a yes, copied by the model with nothing sent (chat_e2e21)
        "sent to the controller", "i have sent", "i've sent",
        // Spanish (chat_e2e21: "He planificado la misión … ¿Quieres que la empiece?" with no call). Questions such as
        // "¿quieres que planifique…?" and facts such as "he llegado" / "he visto" are not claims and are not listed.
        "he planificado", "he preparado la misi", "he iniciado", "he empezado", "he comenzado", "he enviado",
        "enviado al controlador", "voy a planificar", "estoy planificando", "voy a cruzar", "estoy cruzando",
        "voy a ir ", "voy hacia", "me dirijo", "estoy yendo", "voy a acercarme", "me estoy acercando", "me acerco",
        "voy a girar", "estoy girando", "voy a moverme", "me estoy moviendo"};
    return std::ranges::any_of(kClaims, [&](std::string_view c) { return low.find(c) != std::string::npos; });
}

/// The reply says the robot is (or will be) keeping somebody in view. Same limits as claims_mission: a phrase list.
[[nodiscard]] inline bool claims_watching(std::string_view reply)
{
    std::string low(reply);
    std::ranges::transform(low, low.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (low.find("ya no te") != std::string::npos) return false;   // "I am no longer watching you"
    static constexpr std::string_view kClaims[] = {
        "i am keeping", "i'm keeping", "i will keep you in", "i'll keep you in", "i am watching", "i'm watching", "i am now watching",
        "i will watch", "i'll watch", "i am tracking", "i'm tracking", "i will keep looking", "i'll keep looking",
        "te sigo con la", "te seguir\u00e9 con la", "no te pierdo de vista", "te estoy mirando", "te mantengo a la vista"};
    return std::ranges::any_of(kClaims, [&](std::string_view c) { return low.find(c) != std::string::npos; });
}

enum class MissionClaim { Fine, Repair, Correct };

/// What to do with a reply: Fine (no claim, or a card is shown / a command was sent this turn: the words are true),
/// Repair (ask the model once more: call plan_mission or say none was planned), Correct (already repaired: tell the
/// person plainly that nothing was planned and nothing will move).
/// `watching_now`: a track order is being executed, so "I am keeping you in view" is simply true.
[[nodiscard]] inline MissionClaim check_mission_claim(std::string_view reply, bool card_shown, bool sent_this_turn,
                                                      bool repaired, bool watching_now = false)
{
    const bool claims = claims_mission(reply) or (not watching_now and claims_watching(reply));
    if (card_shown or sent_this_turn or not claims) return MissionClaim::Fine;
    return repaired ? MissionClaim::Correct : MissionClaim::Repair;
}

/// What the history keeps in place of a reply that claimed an action no tool backs. The person already saw the words;
/// the model must not: kept, they become the template for its next claim (chat_e2e21 copied "He planificado…" and then
/// the fast path's "Sent to the controller: …", each time with no call).
inline constexpr std::string_view kUnbackedClaimNote =
    "(That reply called no tool: nothing was planned or sent, and the robot did not move.)";

/// The words of a reply as the history keeps them: unchanged when they are true (Fine), the note otherwise.
[[nodiscard]] inline std::string history_reply(std::string_view reply, MissionClaim verdict)
{
    return verdict == MissionClaim::Fine ? std::string(reply) : std::string(kUnbackedClaimNote);
}

/// …and what it keeps of a TRUE "I am keeping you in view" that needed no tool because the robot was already doing it: the
/// words became the answer to the next request, with nothing started (live 2026-12-28, gemma4:12b, 0/4; with this 4/4).
inline constexpr std::string_view kAlreadyWatchingNote =
    "(They were already being kept in view when they said that, so no tool was needed.)";

/// A wake goes to the model as a user-role message that says it is NOT the person speaking.
[[nodiscard]] inline std::string wake_message(std::string_view note)
{
    return "(robot event, not the person) " + std::string(note);
}

/// The `report` step ran: its topic and the room's objects AT THAT INSTANT (the robot keeps moving while the model
/// writes, so the answer is about the snapshot, never about the STATE of the reply's time; spec §5.3).
/// `skipped`: the steps skipped BEFORE it (skipped_steps), named so the model does not say they happened (chat_e2e2:
/// the go_to was skipped for no_route and the model said "I have arrived at the location where I last saw chair_34").
[[nodiscard]] inline std::string report_wake(std::string_view topic, std::string_view room, std::string_view objects,
                                             const std::vector<std::string>& skipped = {})
{
    std::string before;
    for (const auto& k : skipped) before += (before.empty() ? "" : "; ") + k;
    return std::format("The mission reached its report step: \"{}\". When it ran the robot was in {}, and this is what "
                       "find_objects answered then:\n{}\n{}Tell the person about it now, from this snapshot only (the robot "
                       "may have moved on since: the STATE is no longer about that room). The mission goes on by itself.",
                       topic, room.empty() ? std::string_view("an unknown room") : room, objects,
                       before.empty() ? std::string{}
                                      : std::format("Before it, these steps were SKIPPED and did not happen: {}. Do not say "
                                                    "the robot reached a place or did anything those steps were for.\n",
                                                    before));
}

/// The top-level steps not done (neither satisfied nor skipped), by their line names, in mission order.
[[nodiscard]] inline std::vector<std::string> undone_steps(const rc::mission::Progress& p, const rc::mission::Mission& m)
{
    using namespace mission_plan_detail;
    using SS = rc::mission::Interpreter::StepState;
    std::vector<std::string> out;
    for (const auto& s : m.steps)
    {
        const auto* v = view_of(p, s.id);
        if (v and (v->state == SS::Satisfied or v->state == SS::Skipped)) continue;
        out.push_back(name_of(s));
    }
    return out;
}

/// `failed|<step>|<outcome>` → what failed, how, what is left, and what the model is to do about it; nullopt when the
/// mission has not failed.
[[nodiscard]] inline std::optional<std::string> failure_wake(const rc::mission::Progress& p, const rc::mission::Mission& m)
{
    using namespace mission_plan_detail;
    if (not p.status.starts_with("failed|")) return std::nullopt;
    const std::string rest = p.status.substr(7);
    const auto bar = rest.find('|');
    const std::string step = rest.substr(0, bar);
    const std::string outcome = bar == std::string::npos ? std::string("no reason given") : rest.substr(bar + 1);
    std::string undone;
    for (const auto& u : undone_steps(p, m)) undone += (undone.empty() ? "" : "; ") + u;
    return std::format("The mission \"{}\" failed at step {}: {}. Steps not done: {}. Tell the person what happened in "
                       "one or two sentences, then either propose a fix with plan_mission (a new mission that finishes "
                       "what is left and brings the robot back where the person wanted it; it only shows a card, and runs "
                       "only on their yes) or explain why there is none. No step is retried by itself.",
                       p.title, name_of(m, step), outcome, undone.empty() ? std::string("none") : undone);
}

/// Every step (any depth) the mission SKIPPED (on_fail=skip after a failure), by line name with its outcome, in order.
[[nodiscard]] inline std::vector<std::string> skipped_steps(const rc::mission::Progress& p, const rc::mission::Mission& m)
{
    using namespace mission_plan_detail;
    std::vector<std::string> out;
    for (const auto& v : p.steps)
        if (v.state == rc::mission::Interpreter::StepState::Skipped)
            out.push_back(std::format("{} ({})", name_of(m, v.id), v.outcome.empty() ? std::string("failed") : v.outcome));
    return out;
}

/// `completed` → one closing sentence. ★ A completed mission may have SKIPPED steps (on_fail=skip): they are named, so
/// the model never tells the person "every step done" about a step that did not happen (anti-goal 1).
[[nodiscard]] inline std::string summary_wake(const rc::mission::Progress& p, const rc::mission::Mission& m)
{
    const double s = p.t1 > p.t0 ? double(p.t1 - p.t0) / 1000.0 : 0.0;
    std::string skipped;
    for (const auto& k : skipped_steps(p, m)) skipped += (skipped.empty() ? "" : "; ") + k;
    if (skipped.empty())
        return std::format("The mission \"{}\" completed ({:.0f} s, every step done). Close it for the person in one short "
                           "sentence; do not repeat what you already reported.", p.title, s);
    return std::format("The mission \"{}\" completed ({:.0f} s) but SKIPPED these steps, which did not happen: {}. Close it "
                       "for the person in one or two short sentences, saying what was skipped; do not repeat what you "
                       "already reported.", p.title, s, skipped);
}

/// A failure's wake was delivered at user turn `fix_turn`: a card planned in that same turn, or in answer to the
/// person's next message (an ASK: their answer), is the fix; anything later is a new subject.
[[nodiscard]] constexpr bool fix_still_open(std::uint64_t fix_turn, std::uint64_t user_turn)
{
    return user_turn == fix_turn or user_turn == fix_turn + 1;
}

// ── a robot event's turn: the model may look, stop and propose, never act (spec §4 anti-goal 2, final review C1) ──

/// The tool result of an acting call the model makes while answering a robot event.
inline constexpr std::string_view kWakeRefusal =
    "REFUSED: during a robot event only plan_mission/stop/cancel_passage may act; propose a fix with plan_mission";

/// What track_person sends: one `track` step, for `seconds` or until it is stopped.
[[nodiscard]] inline std::expected<rc::mission::Mission, std::string> track_mission(const std::string& person,
                                                                                    std::optional<double> seconds)
{
    if (seconds.has_value() and not (std::isfinite(*seconds) and *seconds > 0.0))
        return std::unexpected(std::string("the time must be a positive number of seconds"));
    auto m = rc::mission::parse_text(std::format("mission \"keep {0} in view\"\n  track {0}{1}\n", person,
                                                 seconds.has_value() ? std::format(" budget_s={}s", *seconds) : std::string{}));
    if (not m.has_value()) return std::unexpected(m.error().message());
    return *m;
}

/// The tools a robot event's turn (a report, a failure, a completion, an agent's late launch result) may offer AND run.
/// Nobody asked for anything in that turn, so nothing may move the robot or change the fleet: an acting call there
/// (cross_door after a failed cross, approach_object mid-mission, agent_control start after a failed launch) would
/// run without the person's yes or supersede the mission they approved. What is left: the read-only tools, `stop` and
/// `cancel_passage` (they only ever halt), and `plan_mission`, which only shows a card that runs on the person's yes.
/// ★ An ALLOW-list: a tool added later is refused in a wake until someone decides it is harmless there.
[[nodiscard]] inline bool allowed_in_wake(std::string_view tool)
{
    static constexpr std::string_view kAllowed[] = {
        "stop", "cancel_passage", "plan_mission",                                                  // halt / propose
        "look", "find_objects", "where_is", "known_rooms", "route_to", "can_see", "imagine_view", "imagine", "agents", "sensors",        // read the world
        "graph_summary", "inspect", "use_skill", "episodes", "episode", "outcome_stats", "last_episode", "where_was", "what_i_learned",
        "show", "draw", "table", "hide_canvas",                                                     // the side canvas
    };
    return std::ranges::find(kAllowed, tool) != std::ranges::end(kAllowed);
}

/// The controller's report on a sent mission (`{…}` JSON) → the line for the person when it REFUSED it before its first
/// step (chat_inbox K::Rejected: state `failed|<reason>`, bt step `-`), else nullopt. A mission that ran and then
/// failed carries its step in the bt and is told by its progress lines instead; a refused one never has any, so
/// without this line the person sees "Sent to the controller" and then nothing (final review I2).
[[nodiscard]] inline std::optional<std::string> mission_refused_note(std::string_view state, std::string_view bt_step,
                                                                     std::string_view title)
{
    if (not state.starts_with("failed") or bt_step != "-") return std::nullopt;
    const auto bar = state.find('|');
    // Interpreter::status() of a mission that ran and failed is "failed|<step id>|<outcome>"; read after it ENDED its bt
    // step is "-" as well, so the step id is what tells it apart from a refusal (chat_e2e15: told twice, once wrongly).
    if (bar != std::string_view::npos)
    {
        const std::string_view rest = state.substr(bar + 1);
        const auto bar2 = rest.find('|');
        const std::string_view id = rest.substr(0, bar2);
        const bool step_id = bar2 != std::string_view::npos and not id.empty()
                             and std::ranges::all_of(id, [](char c) { return std::isdigit(static_cast<unsigned char>(c)) or c == '.'; });
        if (step_id) return std::nullopt;
    }
    const std::string why = bar == std::string_view::npos ? std::string("no reason given") : std::string(state.substr(bar + 1));
    return std::format("The controller REFUSED the mission \"{}\" before its first step: {}. Nothing ran and the robot did "
                       "not move. Tell the person in one sentence; a fix is a new plan_mission, only if they want one.",
                       title, why);
}


// ── Place preferences in plans (2026-12-08, person-preferences spec §3) ────────────────────────────────────────────────
// A plan that enters a room the person asked it to keep out of (or uses a door they asked it not to use), at strength
// "dont" or "never", is a CONFLICT: never silently obeyed or refused. When the person's request names that place, they
// are asked ("Go anyway?"; yes runs the plan unchanged, the preference stays). When it does not, the planner is sent
// back to route around it. A "rather" is a cost the routes already pay (topology.h), never a question.

namespace mission_plan_detail
{
inline void places_of(const std::vector<rc::mission::Step>& steps, std::vector<std::string>& rooms, std::vector<std::string>& doors)
{
    for (const auto& s : steps)
    {
        if (s.op == "cross")
        {
            if (const auto d = s.ref("door")) doors.push_back(d->name);
            if (const auto e = s.string("expect")) rooms.push_back(*e);
        }
        else if (s.op == "explore")
        {
            if (const auto r = s.ref("room")) rooms.push_back(r->name);
        }
        else if (s.op == "go_to")
        {
            if (const auto r = s.ref("to"); r and r->kind == rc::mission::Ref::Kind::Node) rooms.push_back(r->name);
        }
        places_of(s.steps, rooms, doors);
    }
}
inline const rc::pref::PlacePreference* first_conflict(const rc::mission::Mission& m, std::span<const rc::pref::PlacePreference> prefs)
{
    std::vector<std::string> rooms, doors;
    places_of(m.steps, rooms, doors);
    for (const auto& p : prefs)
    {
        if (p.level == rc::pref::Level::rather or p.kind == rc::pref::Kind::prefer_room) continue;
        const auto& in = p.kind == rc::pref::Kind::avoid_room ? rooms : doors;
        if (std::ranges::find(in, p.target) != in.end()) return &p;
    }
    return nullptr;
}
}   // namespace mission_plan_detail

/// "You asked me never to go into room_3 ("bathroom"). Go anyway?" for the first step that enters an avoided room or
/// uses an avoided door at strength dont/never; nullopt when the plan respects them.
[[nodiscard]] inline std::optional<std::string> preference_conflict(const rc::mission::Mission& m,
                                                                    std::span<const rc::pref::PlacePreference> prefs,
                                                                    const std::map<std::string, std::string>& room_names)
{
    const auto* p = mission_plan_detail::first_conflict(m, prefs);
    if (not p) return std::nullopt;
    std::string target = p->target;
    if (const auto it = room_names.find(p->target); it != room_names.end()) target += std::format(" (\"{}\")", it->second);
    const std::string_view how = p->level == rc::pref::Level::never ? "never to" : "not to";
    return p->kind == rc::pref::Kind::avoid_room ? std::format("You asked me {} go into {}. Go anyway?", how, target)
                                                 : std::format("You asked me {} use {}. Go anyway?", how, target);
}

struct PrefDecision
{
    enum class Kind { none, ask, fix };
    Kind kind = Kind::none;
    std::string text{};   ///< ask: the question for the person; fix: the error sent back to the planner
};

/// What the chat does with a checked plan and the person's preferences: nothing; ASK them (their request names the
/// place: by its room/door name or the name they gave it); or send the planner back to route around it.
[[nodiscard]] inline PrefDecision preference_decision(const rc::mission::Mission& m, std::span<const rc::pref::PlacePreference> prefs,
                                                      const std::map<std::string, std::string>& room_names, std::string_view request)
{
    const auto question = preference_conflict(m, prefs, room_names);
    if (not question) return {};
    const auto* p = mission_plan_detail::first_conflict(m, prefs);
    // a whole-word match on the normalised request (words joined by '_'): room_1 is not in "go_to_room_10"
    const std::string req = "_" + norm_name(request) + "_";
    const auto says = [&](std::string_view name) { return not name.empty() and req.contains("_" + norm_name(name) + "_"); };
    bool named = says(p->target);
    if (const auto it = room_names.find(p->target); it != room_names.end()) named = named or says(it->second);
    if (named) return {PrefDecision::Kind::ask, *question};
    const std::string_view what = p->kind == rc::pref::Kind::avoid_room ? "go into" : "use";
    return {PrefDecision::Kind::fix,
            std::format("route around {}: the person asked {} {} it (a preference in the STATE); the request does not "
                        "need it, so do not {} it", p->target, p->level == rc::pref::Level::never ? "never to" : "not to", what, what)};
}

}   // namespace rc::chat
