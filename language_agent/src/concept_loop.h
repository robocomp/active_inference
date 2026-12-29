#pragma once
// The concept-creation loop as a pure state machine. A residual cluster in view is looked at and named (retina's label on it, the VLM on the
// crop); the developer is asked for permission to CREATE; on a NEW "yes": create -> install -> start, and the agent is on TRIAL. When it holds
// an object seen from more than one standpoint and the cluster has dissolved, the developer is asked to VALIDATE: yes makes it permanent, no
// stops the agent and undoes the install. It never becomes permanent by default. Each event returns the next Action for the wiring to carry
// out; this header does no I/O. Action::text: run_create = the label; run_install = the staged_dir the create driver reported; start_agent /
// stop_agent = the agent's name; send_claim = the target of an `is_a` report, answered with on_claim_sent; say / report = developer-facing text; the others none.
#include "concept_names.h"
#include "concept_trial.h"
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
#include <utility>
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
    enum class Stage { idle, looking, vlm, asked, creating, installing, starting, trial, validating, ask_stop, concluding, done, failed };

    struct Action
    {
        enum Kind { none, say, look, ask_vlm, run_create, run_install, start_agent, stop_agent, run_accept, run_reject, report, send_claim } kind = none;
        std::string text;
    };

    /// trial_timeout_ms: how long a trial may show nothing before the robot says what is missing, once (ConceptLoop.ConfirmTimeoutS).
    explicit ConceptLoop(std::int64_t trial_timeout_ms = 180000) : trial_timeout_ms_(trial_timeout_ms) {}

    /// detected: what retina publishes. creatable: the ones a concept can be made for, rejected ones included (the developer may name one).
    void set_vocabulary(std::vector<std::string> detected, std::vector<std::string> creatable)
    { detected_ = std::move(detected); creatable_ = std::move(creatable); }
    /// Labels whose concept the developer has rejected (trial.json records).
    void set_rejected(std::set<std::string> r) { rejected_ = std::move(r); }
    [[nodiscard]] bool rejected(const std::string& label) const { return rejected_.contains(label) and not asked_again_.contains(label); }
    /// How long a yes to the FIRST question still counts. The second one stays open until it is answered.
    void set_confirm_window_ms(std::int64_t ms) { confirm_window_ms_ = ms; }
    [[nodiscard]] std::int64_t confirm_window_ms() const { return confirm_window_ms_; }

    [[nodiscard]] Stage stage() const { return stage_; }
    [[nodiscard]] bool busy() const { return stage_ != Stage::idle and stage_ != Stage::done and stage_ != Stage::failed; }
    [[nodiscard]] const std::string& label() const { return label_; }
    [[nodiscard]] const std::string& agent() const { return agent_; }
    [[nodiscard]] bool parked(std::uint64_t id) const { return parked_.contains(id); }

    /// `where` is where the cluster lies from the robot (where_of_turn); empty when it cannot place it, and then the room names it.
    Action on_candidate(const ResidualObs& o, std::int64_t, std::string_view where)
    {
        if (busy() or parked_.contains(o.id)) return {};
        begin(o);
        stage_ = Stage::looking;
        place_ = where.empty() ? std::format("in {}", o.room_name) : std::string(where);
        return {Action::look, {}};
    }

    /// Nobody has been asked anything yet: a look that fails ends quietly and the cluster may be looked at again.
    Action on_look_done(bool ok, std::string)
    {
        if (stage_ != Stage::looking) return {};
        stage_ = ok ? Stage::vlm : Stage::idle;
        return ok ? Action{Action::ask_vlm, {}} : Action{};
    }

    /// The two names. Retina's decides, because the new agent lives on retina's masks: without one there is no question.
    Action on_names(const std::expected<VlmAnswer, std::string>& vlm, const std::optional<std::string>& retina_label, std::int64_t now_ms)
    {
        if (stage_ != Stage::vlm and stage_ != Stage::looking) return {};
        const std::string seen = vlm.has_value() ? concept_detail::lower_trim(vlm->label) : std::string{};
        if (not retina_label.has_value() or seen == "none") { park(); stage_ = Stage::idle; return {}; }
        label_ = *retina_label;
        const std::string a = concept_names::with_article(label_);
        std::string name = std::format("I think it is {}. Shall I create a concept for it?", a);
        if (not vlm.has_value()) name = std::format("The detector calls it {}. Shall I create a concept for it?", a);
        else if (seen != label_)
            name = std::format("The detector calls it {}, but to me it looks like {}. Shall I create a concept for {}?", a, concept_names::with_article(seen), a);
        stage_ = Stage::asked; asked_ms_ = now_ms;
        return {Action::say, std::format("There is something unexplained {}. {}", place_, name)};
    }

    /// Only a NEW message counts. First question: a plain yes, or a name in place of the one offered; anything else is a no. Second question:
    /// a plain yes or a plain no; anything else leaves it open, and from then on "keep / remove the <label>" answers it, while a bare yes, which
    /// may be about something else by then, gets the question back.
    Action on_owner_message(std::string_view text, bool is_new_message, std::int64_t now_ms)
    {
        if (not is_new_message) return {};
        switch (stage_)
        {
            case Stage::asked: return answer_create(text, now_ms);
            case Stage::validating:
            {
                const auto verdict = answer_validate(text);
                if (not verdict.has_value())
                {
                    // "yes" or "now it is right" after another message: said about the object or about something else, so it is asked, not guessed.
                    // (A yes to a mission, claim or agent question never gets here: ChatSession resolves those first.)
                    if (not plain_answers_ and (fleet::is_yes(text) or says_right(text)))
                    {
                        plain_answers_ = true;
                        return {Action::say, std::format("Do you mean the {}? Shall I keep its concept?", label_)};
                    }
                    plain_answers_ = false;
                    return {};
                }
                if (*verdict)
                {
                    if (facts_.agent_alive)
                    {
                        stage_ = Stage::concluding; reject_ = false;
                        if (named_ and not given_) return claim(true, {Action::run_accept, {}});
                        return {Action::run_accept, {}};
                    }
                    stage_ = Stage::trial;
                    return {Action::say, std::format("{} is not running, so I cannot keep it now. I will ask again when it holds the {}.", agent_, label_)};
                }
                return stop();
            }
            case Stage::ask_stop:
                if (fleet::is_yes(text)) return stop();
                stage_ = Stage::trial;
                return {};
            default: return {};
        }
    }

    /// "create a concept for a bathtub": the developer lifts an earlier no on that label.
    Action on_request(const std::string& label)
    {
        asked_again_.insert(label);
        std::erase_if(parked_, [&](const auto& kv) { return kv.second.empty() or kv.second == label; });
        return {Action::say, std::format("All right. When I see something unexplained that could be {}, I will ask you.", concept_names::with_article(label))};
    }

    /// The same request with the thing in view. The developer has brought it up, so it needs no residual: a mirror on its wall never leaves one.
    /// It is still a question, because the drawing shows WHICH thing is meant.
    Action on_request_seen(const std::string& label, std::string_view where, std::int64_t now_ms)
    {
        if (busy()) return {Action::say, std::format("I am still busy with the concept of {}. Tell me again when that is over.", concept_names::with_article(label_))};
        begin(ResidualObs{});
        asked_again_.insert(label);
        label_ = label;
        stage_ = Stage::asked; asked_ms_ = now_ms;
        return {Action::say, std::format("I see {}{}{}. Shall I create a concept for it?", concept_names::with_article(label), where.empty() ? "" : " ", where)};
    }

    /// The developer names an object the robot holds: "sofa_1 is an armchair". give / back: the claims (rc::reported::encode_class, with the
    /// object's place) that make it the named class's, and that return it to the class it is held as.
    struct Named { std::string object, held_as, give, back; bool has_concept = false, running = false; };
    [[nodiscard]] bool naming() const { return named_.has_value(); }
    /// One question, one yes: the statement read back, and with it the permission to create the concept when there is none. The claim is sent
    /// when an agent that can hold the object runs, never before.
    Action on_named(const Named& n, const std::string& label, std::int64_t now_ms)
    {
        const std::string a = concept_names::with_article(label);
        if (busy()) return {Action::say, std::format("I am still busy with the concept of {}. Tell me again when that is over.", concept_names::with_article(label_))};
        if (not std::ranges::contains(detected_, label)) return {Action::say, std::format("My detector does not know the word {}, so I cannot learn it.", label)};
        if (not n.has_concept and not std::ranges::contains(creatable_, label)) return {Action::say, std::format("I cannot make a concept for {}.", a)};
        if (n.has_concept and not n.running)
            return {Action::say, std::format("The agent of the {} is not running, so {} would be nobody's. Start it and tell me again.", label, n.object)};
        begin(ResidualObs{});
        named_ = n; label_ = label;
        stage_ = Stage::asked; asked_ms_ = now_ms;
        std::string q = label == n.held_as ? std::format("{} is {}, as I took it \xE2\x80\x94 you are telling me?", n.object, a)
                                           : std::format("{} is {}, not {} \xE2\x80\x94 you are telling me?", n.object, a, concept_names::with_article(n.held_as));
        if (not n.has_concept) q += std::format(" I have no concept for {}. Shall I create one?", a);
        return {Action::say, std::move(q)};
    }
    /// What was waiting for the claim to be out.
    Action on_claim_sent() { return std::exchange(after_claim_, Action{}); }

    Action on_create(std::string_view json_line)
    {
        if (stage_ != Stage::creating) return {};
        if (concept_detail::json_str(json_line, "status") != "ok")
            return fail(std::format("Creating the '{}' concept failed at stage {}: {}", label_,
                                    concept_detail::json_str(json_line, "stage"), concept_detail::json_str(json_line, "reason")));
        const std::string staged = concept_detail::json_str(json_line, "staged_dir");
        if (staged.empty()) return fail("Creating the concept reported no staged directory.");
        shape_ = concept_detail::json_str(json_line, "shape");
        error_ratio_ = concept_detail::json_str(json_line, "error_ratio");
        size_note_ = concept_detail::json_str(json_line, "size_note");
        stage_ = Stage::installing;
        return {Action::run_install, staged};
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

    /// A new agent that does not start is undone at once: nothing was shown, so there is nothing to validate. One that was already on trial
    /// before a restart of the robot stays on trial.
    Action on_agent_started(bool ok)
    {
        if (stage_ != Stage::starting) return {};
        if (ok)
        {
            stage_ = Stage::trial;
            return named_ and not given_ ? claim(true, {}) : Action{};
        }
        if (resumed_)
        {
            stage_ = Stage::trial;
            return {Action::say, std::format("{} is on trial, but it did not start.", agent_)};
        }
        never_started_ = true; reject_ = true; stage_ = Stage::concluding;
        return {Action::run_reject, {}};
    }

    /// The robot was restarted during a trial.
    Action resume_trial(const TrialRecord& r)
    {
        if (busy() or r.state != "trial") return {};
        begin(ResidualObs{});
        label_ = r.label; agent_ = r.agent; shape_ = r.shape; error_ratio_ = r.error_ratio; size_note_ = r.size_note;
        resumed_ = true;
        if (not r.back.empty()) { named_ = Named{.object = {}, .held_as = {}, .give = r.give, .back = r.back}; given_ = true; }
        stage_ = Stage::starting;
        return {Action::start_agent, agent_};
    }

    /// The latest reading of the graph. The second question comes when there is something to show, from two standpoints or more: from one, the
    /// drawing can fit the image while the depth and the far side are wrong.
    Action on_trial(const TrialFacts& f, std::int64_t now_ms)
    {
        facts_ = f;
        if (stage_ != Stage::trial) return {};
        if (trial_start_ms_ < 0) trial_start_ms_ = now_ms;
        const bool waited = now_ms - trial_start_ms_ > trial_timeout_ms_;
        if (f.agent_alive and f.covers and f.dissolved and f.views >= 2)
        {
            if (f.moving and not waited) return {};   // a robot that never stops does not hold the question for ever
            open_validation();
            return {Action::say, second_question()};
        }
        if (stop_asked_ or not waited) return {};
        stop_asked_ = true; stage_ = Stage::ask_stop;
        return {Action::say, std::format("{} is on trial, but {}. Shall I stop the trial?", agent_, missing())};
    }

    Action on_agent_stopped(bool ok)
    {
        if (stage_ != Stage::concluding or not reject_) return {};
        if (ok) return {Action::run_reject, {}};
        open_validation();   // the files of a live agent are never moved; a new yes or no is still taken
        return {Action::say, std::format("I could not stop {}, so nothing was removed. It is still on trial.", agent_)};
    }

    Action on_concluded(std::string_view json_line)
    {
        if (stage_ != Stage::concluding) return {};
        const bool ok = concept_detail::json_str(json_line, "status") == "ok";
        const std::string a = concept_names::with_article(label_);
        if (not ok)
        {
            const std::string why = concept_detail::json_str(json_line, "reason");
            open_validation();
            return {Action::say, std::format("I could not {} the {} concept: {}. It is still on trial.", reject_ ? "remove" : "keep", label_, why)};
        }
        park(); named_.reset();
        if (not reject_)
        {
            stage_ = Stage::done;
            return {Action::report, std::format("The {} concept is permanent now. Its files are not committed: that is yours to do.", label_)};
        }
        rejected_.insert(label_); asked_again_.erase(label_);
        stage_ = never_started_ ? Stage::failed : Stage::done;
        return {Action::report, std::format("{}I will not propose it again until you ask me to create a concept for {}.",
                                            never_started_ ? std::format("{} did not start, so I have removed it. ", agent_)
                                                           : std::format("I have removed the {} concept. ", label_), a)};
    }

private:
    [[nodiscard]] std::optional<bool> answer_validate(std::string_view text) const
    {
        if (plain_answers_ and (fleet::is_yes(text) or says_right(text))) return true;
        if (plain_answers_ and is_no(text)) return false;
        const std::string t = concept_detail::lower_trim(text);
        const auto has = [&](std::string_view w) { return concept_names::has_words(t, w); };
        if (t.contains('?') or t.contains("n't") or has("not") or not has(label_)) return std::nullopt;
        if (has("keep")) return true;
        if (has("remove")) return false;
        return std::nullopt;
    }

    /// The whole message says that it is right: "now it is right", "that's correct".
    static bool says_right(std::string_view text)
    {
        std::string t = concept_detail::lower_trim(text);
        std::erase(t, ',');
        while (not t.empty() and (t.back() == '.' or t.back() == '!')) t.pop_back();
        for (const std::string_view w : {"yes ", "now "}) if (t.starts_with(w)) t.erase(0, w.size());
        if (t.ends_with(" now")) t.resize(t.size() - 4);
        static const std::set<std::string> right{"right", "correct", "it is right", "it's right", "that is right", "that's right", "it is correct", "it's correct",
                                                 "that is correct", "that's correct", "it looks right", "looks right"};
        return right.contains(t);
    }

    static bool is_no(std::string_view text)
    {
        std::string t = concept_detail::lower_trim(text);
        std::erase(t, ',');
        while (not t.empty() and (t.back() == '.' or t.back() == '!')) t.pop_back();
        static const std::set<std::string> no{"no", "nope", "wrong", "it is wrong", "no it is wrong", "no it's wrong", "it is not right", "no it is not right",
                                              "no it's not right", "reject it", "no reject it", "remove it", "no remove it"};
        return no.contains(t) or (concept_names::has_words(t, "no") and corrected_label(text, {}).has_value());
    }

    Action answer_create(std::string_view text, std::int64_t now_ms)
    {
        if (named_)
        {
            if (now_ms - asked_ms_ > confirm_window_ms_ or not fleet::is_yes(text)) { named_.reset(); stage_ = Stage::idle; return {}; }
            if (not named_->has_concept) { asked_again_.insert(label_); stage_ = Stage::creating; return {Action::run_create, label_}; }
            stage_ = Stage::idle;
            const Action a = claim(true, {});
            named_.reset();
            return a;
        }
        if (now_ms - asked_ms_ <= confirm_window_ms_)
        {
            if (fleet::is_yes(text)) { stage_ = Stage::creating; return {Action::run_create, label_}; }
            if (const auto other = corrected_label(text, detected_); other.has_value())
            {
                if (std::ranges::contains(creatable_, *other)) { label_ = *other; stage_ = Stage::creating; return {Action::run_create, label_}; }
                park(); stage_ = Stage::idle;
                if (std::ranges::contains(detected_, *other))
                    return {Action::say, std::format("I already have a concept for {}, or cannot make one, so I leave this alone.", concept_names::with_article(*other))};
                return {Action::say, std::format("My detector does not know the word {}, so I cannot learn it.", *other)};
            }
        }
        park(); stage_ = Stage::idle;
        return {};
    }

    void open_validation() { stage_ = Stage::validating; plain_answers_ = true; }
    /// The object goes back to the class it was held as BEFORE the agent that holds it now is stopped.
    Action stop()
    {
        stage_ = Stage::concluding; reject_ = true;
        const Action a{Action::stop_agent, agent_};
        return named_ and given_ ? claim(false, a) : a;
    }
    Action claim(bool give, Action then) { given_ = give; after_claim_ = std::move(then); return {Action::send_claim, give ? named_->give : named_->back}; }

    /// Everything about one thing, forgotten when the next one begins.
    void begin(const ResidualObs& o)
    {
        obs_ = o; place_.clear(); label_.clear(); agent_.clear(); shape_.clear(); error_ratio_.clear(); size_note_.clear();
        trial_start_ms_ = -1; stop_asked_ = resumed_ = never_started_ = reject_ = given_ = false;
        facts_ = {}; named_.reset(); after_claim_ = {};
    }

    /// The size, then what the developer should know before believing it. The numbers are stated, never compared with a limit.
    [[nodiscard]] std::string second_question() const
    {
        const auto& f = facts_;
        std::string q = std::format("This is what I learned: {}, {:.2f} x {:.2f} m and {:.2f} m high. ", concept_names::with_article(label_),
                                    std::max(f.size.w, f.size.d), std::min(f.size.w, f.size.d), f.size.h);
        if (shape_ == "box") q += "I model it as one solid box. ";
        q += std::format("Between the places I saw it from, its longer side varied by about {} cm; that is not how far it is from the truth", std::lround(100.f * f.size_sd));
        if (f.times_started > 1) q += std::format(", and I have started it {} times", f.times_started);
        if (not error_ratio_.empty()) q += std::format(". In my synthetic test, its worst size was wrong by {} times the error I claimed", error_ratio_);
        if (not size_note_.empty())
            q += ". The reviewer of my card doubts the typical size I started from: " + (size_note_.ends_with('.') ? size_note_.substr(0, size_note_.size() - 1) : size_note_);
        return q + ". Is it right?";
    }

    [[nodiscard]] std::string missing() const
    {
        if (not facts_.agent_alive) return "it is not running";
        std::string m = facts_.times_started > 1 ? std::format("I keep losing it: I have started it {} times", facts_.times_started) : "";
        if (not facts_.covers) return m.empty() ? std::format("no {} covers the place yet", label_) : m;
        if (not facts_.dissolved) m += std::string(m.empty() ? "" : " and ") + "part of the thing is still unexplained";
        if (facts_.views < 2) m += std::string(m.empty() ? "" : " and ") + "I have seen it from one place only";
        return m;
    }

    /// Every outcome parks the cluster: the developer is not asked again about something already handled.
    void park() { if (obs_.id != 0) parked_.insert_or_assign(obs_.id, label_); }
    Action fail(std::string why) { stage_ = Stage::failed; park(); named_.reset(); return {Action::report, std::move(why)}; }

    std::int64_t trial_timeout_ms_, confirm_window_ms_ = fleet::kConfirmWindowMs;
    Stage stage_ = Stage::idle;
    ResidualObs obs_;
    TrialFacts facts_;
    std::int64_t asked_ms_ = 0, trial_start_ms_ = -1;
    std::string place_, label_, agent_, shape_, error_ratio_, size_note_;
    bool stop_asked_ = false, resumed_ = false, never_started_ = false, reject_ = false;
    std::optional<Named> named_;  // an object of another class is what the concept is for
    bool given_ = false;          // ... and its claim is out
    Action after_claim_;
    bool plain_answers_ = true;   // nothing else has been written since the second question
    std::vector<std::string> detected_, creatable_;
    std::set<std::string> rejected_, asked_again_;
    std::map<std::uint64_t, std::string> parked_;   // cluster id -> the name it was given ("" = none)
};

}   // namespace rc::chat
