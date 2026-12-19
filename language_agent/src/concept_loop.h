#pragma once
// The concept-creation loop as a pure state machine (std + residual_watch.h's ResidualObs). The language agent raises a
// stable residual cluster, asks the owner, and on a NEW "yes" runs: look -> VLM -> create -> install -> start ->
// confirm in the graph. Each event returns the next Action for the wiring to carry out; this header does no I/O.
// Hand-offs carried in Action::text: ask_vlm none; run_create = the accepted label; run_install = the staged_dir
// the create driver reported; start_agent = the agent name the install driver reported; say/report = owner-facing text.
// Confirmation reuses fleet::kConfirmWindowMs and fleet::is_yes. The confirm timeout never emits a stop: the new
// agent keeps running and the owner decides.
#include "fleet_control.h"
#include "residual_watch.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <expected>
#include <format>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace rc::chat
{

struct VlmAnswer
{
    std::string label;
    std::string description;
};

namespace concept_detail
{
/// The string value of a top-level key in a flat JSON object line ("" when absent); handles \" \\ \n \t escapes.
[[nodiscard]] inline std::string json_str(std::string_view j, std::string_view key)
{
    const std::string pat = std::format("\"{}\"", key);
    for (std::size_t from = 0;;)
    {
        const auto k = j.find(pat, from);
        if (k == std::string_view::npos) return {};
        std::size_t i = k + pat.size();
        while (i < j.size() and std::isspace(static_cast<unsigned char>(j[i]))) ++i;
        if (i >= j.size() or j[i] != ':') { from = k + 1; continue; }
        ++i;
        while (i < j.size() and std::isspace(static_cast<unsigned char>(j[i]))) ++i;
        if (i >= j.size() or j[i] != '"') return {};
        std::string out;
        for (++i; i < j.size() and j[i] != '"'; ++i)
        {
            if (j[i] == '\\' and i + 1 < j.size())
            {
                ++i;
                out += j[i] == 'n' ? '\n' : j[i] == 't' ? '\t' : j[i];
            }
            else out += j[i];
        }
        return out;
    }
}
[[nodiscard]] inline std::string lower_trim(std::string_view s)
{
    while (not s.empty() and std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (not s.empty() and std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    std::string t(s);
    for (auto& c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return t;
}
}   // namespace concept_detail

/// {"label":"...","description":"..."}; the label must be non-empty, it is lower-cased and trimmed.
[[nodiscard]] inline std::expected<VlmAnswer, std::string> parse_vlm_answer(std::string_view json)
{
    VlmAnswer a{concept_detail::lower_trim(concept_detail::json_str(json, "label")),
                concept_detail::json_str(json, "description")};
    if (a.label.empty()) return std::unexpected("the VLM reply has no label");
    return a;
}

/// The way a person says where a thing lies, from the turn that would face it (turn_to_face_deg: + = to the left).
/// The four quarters are the words' own partition of the circle, not a tuned cut.
[[nodiscard]] inline std::string_view where_of_turn(int turn_deg)
{
    const int a = turn_deg < 0 ? -turn_deg : turn_deg;
    if (a <= 45) return "in front of me";
    if (a >= 135) return "behind me";
    return turn_deg > 0 ? "to my left" : "to my right";
}

class ConceptLoop
{
public:
    enum class Stage { idle, asked, looking, vlm, creating, installing, starting, confirming, done, failed };

    struct Action
    {
        enum Kind { none, say, look, ask_vlm, run_create, run_install, start_agent, report } kind = none;
        std::string text;
    };

    /// confirm_timeout_ms: how long the graph has to show the object and the dissolved residual (ConceptLoop.ConfirmTimeoutS).
    explicit ConceptLoop(std::int64_t confirm_timeout_ms = 180000) : confirm_timeout_ms_(confirm_timeout_ms) {}

    [[nodiscard]] Stage stage() const { return stage_; }
    [[nodiscard]] bool busy() const { return stage_ != Stage::idle and stage_ != Stage::done and stage_ != Stage::failed; }

    /// `where` is where the cluster lies from the robot (where_of_turn, e.g. "in front of me"); empty when the robot
    /// cannot place it relative to itself, and then the room names it.
    Action on_candidate(const ResidualObs& o, std::int64_t now_ms, std::string_view where = {})
    {
        if (busy() or parked_.contains(o.id)) return {};
        obs_ = o; asked_ms_ = now_ms; stage_ = Stage::asked;
        label_.clear(); staged_dir_.clear(); agent_.clear(); confirm_start_ms_ = -1;
        object_seen_ = residual_gone_ = false;
        const std::string place = where.empty() ? std::format("in {}", o.room_name) : std::string(where);
        return {Action::say, std::format("There is something unexplained {}. Shall I find out what it is?", place)};
    }

    /// Only a NEW message from the owner, within the confirm window, that is a plain yes starts the work; any other
    /// new message answers "no" and parks the node. A message already seen when the question was asked is ignored.
    /// How long a yes still counts after the question (default: fleet's window). The agent widens it to "until the next
    /// message" (owner 12-19: a person may answer minutes later; the question is held, not nagged).
    void set_confirm_window_ms(std::int64_t ms) { confirm_window_ms_ = ms; }
    [[nodiscard]] std::int64_t confirm_window_ms() const { return confirm_window_ms_; }

    Action on_owner_message(std::string_view text, bool is_new_message, std::int64_t now_ms)
    {
        if (stage_ != Stage::asked or not is_new_message) return {};
        if (now_ms - asked_ms_ > confirm_window_ms_ or not fleet::is_yes(text))
        {
            parked_.insert(obs_.id);
            stage_ = Stage::idle;
            return {};
        }
        stage_ = Stage::looking;
        return {Action::look, {}};
    }

    Action on_look_done(bool ok, std::string why)
    {
        if (stage_ != Stage::looking) return {};
        if (not ok) return fail(std::format("I could not look at it: {}", why));
        stage_ = Stage::vlm;
        return {Action::ask_vlm, {}};
    }

    /// The filtered vocabulary (concept_view::usable_labels) is empty: nothing is left to ask the VLM, so say so and stop.
    Action on_no_vocabulary()
    {
        if (stage_ != Stage::vlm) return {};
        return fail("Every label retina detects already has a concept, or cannot be made into one, so there is nothing to ask the VLM.");
    }

    Action on_vlm(const std::expected<VlmAnswer, std::string>& ans, const std::vector<std::string>& accepted_labels)
    {
        if (stage_ != Stage::vlm) return {};
        if (not ans.has_value()) return fail(std::format("The VLM gave no usable answer: {}", ans.error()));
        const std::string label = concept_detail::lower_trim(ans->label);
        if (label.empty()) return fail("The VLM gave no label.");
        if (std::ranges::find(accepted_labels, label) == accepted_labels.end())
            return fail(std::format("The VLM calls it '{}', which retina does not detect, so no agent could use it.", label));
        label_ = label;
        stage_ = Stage::creating;
        return {Action::run_create, label_};
    }

    Action on_create(std::string_view json_line)
    {
        if (stage_ != Stage::creating) return {};
        if (concept_detail::json_str(json_line, "status") != "ok")
            return fail(std::format("Creating the '{}' concept failed at stage {}: {}", label_,
                                    concept_detail::json_str(json_line, "stage"), concept_detail::json_str(json_line, "reason")));
        staged_dir_ = concept_detail::json_str(json_line, "staged_dir");
        if (staged_dir_.empty()) return fail("Creating the concept reported no staged directory.");
        stage_ = Stage::installing;
        return {Action::run_install, staged_dir_};
    }

    Action on_install(std::string_view json_line)
    {
        if (stage_ != Stage::installing) return {};
        agent_ = concept_detail::json_str(json_line, "agent");
        if (concept_detail::json_str(json_line, "status") != "ok" or agent_.empty())
            return fail(std::format("Installing the '{}' concept failed: {}", label_, concept_detail::json_str(json_line, "reason")));
        stage_ = Stage::starting;
        return {Action::start_agent, agent_};
    }

    Action on_agent_started(bool ok)
    {
        if (stage_ != Stage::starting) return {};
        if (not ok) return fail(std::format("{} was installed but did not start.", agent_));
        stage_ = Stage::confirming;
        return {};
    }

    /// object_covers_centre: an object of the new class covers the cluster's centre; residual_gone: the residual node is gone.
    Action on_graph(bool object_covers_centre, bool residual_gone, std::int64_t now_ms)
    {
        if (stage_ != Stage::confirming) return {};
        object_seen_ = object_covers_centre;
        residual_gone_ = residual_gone;
        if (confirm_start_ms_ < 0) confirm_start_ms_ = now_ms;
        if (object_seen_ and residual_gone_)
        {
            stage_ = Stage::done;
            parked_.insert(obs_.id);
            return {Action::report, std::format("done: {} now has an object covering the cluster and the residual has dissolved.", agent_)};
        }
        return check_timeout(now_ms);
    }

    /// Advances the clock only: the timeout report names what the LAST graph reading says is missing.
    Action on_tick(std::int64_t now_ms)
    {
        if (stage_ != Stage::confirming) return {};
        if (confirm_start_ms_ < 0) confirm_start_ms_ = now_ms;
        return check_timeout(now_ms);
    }

private:
    Action check_timeout(std::int64_t now_ms)
    {
        if (now_ms - confirm_start_ms_ <= confirm_timeout_ms_) return {};
        stage_ = Stage::failed;
        parked_.insert(obs_.id);
        std::string missing;
        if (not object_seen_) missing += "no object of the new class covers the cluster's centre yet";
        if (not residual_gone_) missing += std::string(missing.empty() ? "" : " and ") + "the residual has not dissolved";
        return {Action::report, std::format("{} is running, but {}. I left it running.", agent_, missing)};
    }

    /// Every terminal outcome parks the node: the owner is not asked again about a residual already handled.
    Action fail(std::string why)
    {
        stage_ = Stage::failed;
        parked_.insert(obs_.id);
        return {Action::report, std::move(why)};
    }

    std::int64_t confirm_timeout_ms_;
    Stage stage_ = Stage::idle;
    ResidualObs obs_;
    std::int64_t asked_ms_ = 0, confirm_start_ms_ = -1;
    std::string label_, staged_dir_, agent_;
    bool object_seen_ = false, residual_gone_ = false;
    std::set<std::uint64_t> parked_;
    std::int64_t confirm_window_ms_ = fleet::kConfirmWindowMs;
};

}   // namespace rc::chat
