// countable_answer_script.h - scripted answers for the tracker replay (ask-when-unsure plan 2, Task 5): the replay plays the person.
//
// `room <name> <node_id>`: that node of the tape is the room of that name (a room left and entered again has two nodes). Otherwise
// one claim per line, `<node_id> <claim>` ("36020223425380384 size|sofa_1#w#1.05#0.05"; # at the start of a line: a comment). It is given at
// the first cycle where that node has ONE unexplained view, so that no moment is picked by hand; all of a node's lines at once. From then on
// the functions the agent runs (countable_answers.h) are run on the REPLAYED belief.
// The class factor is re-decided here for the answered objects only, each on its own Λ (its twins' exclusion needs the siblings the tape's
// own class step used): an object whose class is no longer kept leaves the replay, and a denied one leaves a Denial.
// Limits: the instance list and the masks each belief received are the tape's. A birth an answer prevents still appears in the list until
// the live run merged it, and an object the live run deleted ends there. Births are therefore the REPLAY'S OWN decisions.
#pragma once

#include <charconv>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "countable_answers.h"
#include "countable_tracker_cycle.h"

namespace rc::countable::trk
{
struct ScriptedAnswer { std::uint64_t node = 0; rc::reported::Report report; bool given = false, refused = false; };

// nullopt: a line that is neither a comment nor a claim (`error` names it).
inline std::optional<std::vector<ScriptedAnswer>> read_answers(const std::string& path, std::string& error,
                                                              std::map<std::uint64_t, std::string>* rooms = nullptr)
{
    std::ifstream f(path);
    if (not f) { error = "cannot read " + path; return std::nullopt; }
    std::vector<ScriptedAnswer> out;
    for (std::string line; std::getline(f, line);)
    {
        if (line.empty() or line[0] == '#') continue;
        if (line.starts_with("room "))
        {
            const auto sp = line.find(' ', 5);
            std::uint64_t id = 0;
            const char* e = line.data() + line.size();
            if (sp == std::string::npos or std::from_chars(line.data() + sp + 1, e, id).ptr != e or id == 0)
            { error = "not a room line: " + line; return std::nullopt; }
            if (rooms != nullptr) (*rooms)[id] = line.substr(5, sp - 5);
            continue;
        }
        ScriptedAnswer a;
        const char *b = line.data(), *e = b + line.size();
        const auto [p, ec] = std::from_chars(b, e, a.node);
        const auto r = ec == std::errc{} and p != e and *p == ' ' ? rc::reported::decode_claim(std::string_view(p + 1, e)) : std::nullopt;
        if (not r) { error = "not a scripted answer: " + line; return std::nullopt; }
        a.report = *r;
        out.push_back(std::move(a));
    }
    if (out.empty()) { error = path + " holds no answer"; return std::nullopt; }
    return out;
}

inline const char* answers_csv_header()
{ return "stamp_ms,cycle,t_s,node_id,node,cx,cy,yaw,w,d,h,held_w,held_d,held_h,held_pose,L_w,L_d,L_h,L_cls_answer,L_exist,contested,views,"
         "unexplained,lambda,L_cls,kept,births_on_it\n"; }

class AnswerScript
{
public:
    std::vector<ScriptedAnswer> answers;
    std::function<void(const std::string&)> on_row;     // one CSV line per cycle and answered object (answers_csv_header())
    std::set<std::uint64_t> gone;                       // left the replay: its class was not kept, or a person denied it
    std::vector<Denial> denials;
    std::map<std::uint64_t, std::string> rooms;         // the tape's room nodes by name (a `room` line); a node with none is a room of its own
    std::string room_name(std::uint64_t id) const { const auto it = rooms.find(id); return it == rooms.end() ? std::to_string(id) : it->second; }
    int births_on_denied = 0;                           // births the replay decided within a denied object's footprint, after the denial
    int after_unexplained = 1;                          // when an answer is given; only a test changes it
    double nats = rc::reported::report_llr(rc::reported::prior_reliability(rc::reported::Family::confirmation));

    // The members of rc::CountableInstance that the shared code reads, around a replayed belief.
    struct Inst
    {
        CountableBelief& ai2_belief;
        rc::ask::BeliefHistory& history;
        bool ai2_initialized = true;
        std::string node_name;
        rc::ask::Answers answers{};
        std::optional<CarriedAnswers> carried{};
        int answer_turns = 0;
        rc::exist::ExistenceBelief existence{0.0f, std::numeric_limits<float>::infinity()}, class_belief{0.0f, std::numeric_limits<float>::infinity()};
        float class_lambda = 0.0f, class_view_base = std::numeric_limits<float>::quiet_NaN(), label_prior_L = 0.0f;
        int births_on_it = 0;
    };
    Inst* find(std::uint64_t id) { const auto it = insts_.find(id); return it == insts_.end() ? nullptr : it->second.get(); }

    // This cycle's end for one replayed instance: weigh what it saw, give what is due, decide its class. After the history was fed.
    struct Cycle { std::int64_t cycle = 0; std::uint64_t stamp_ms = 0, room = 0; double t_s = 0.0; std::string_view own_class; };
    void cycle_end(std::uint64_t id, const std::string& node, CountableBelief& b, rc::ask::BeliefHistory& h, bool measured, float rho_cam,
                   const Cycle& c, const CoreParams& p)
    {
        if (gone.contains(id)) return;
        auto& slot = insts_[id];
        const ClassShapePrior prior = p.plaus.class_shape_prior();      // the class factor's prior; a belief's own params do not carry it
        if (not slot or not slot->ai2_initialized)
        {   // the belief is new to the script; answers it was carrying are stated to it now
            auto n = std::make_unique<Inst>(Inst{.ai2_belief = b, .history = h, .node_name = node});
            n->label_prior_L = logit(prior.p_label_true);
            n->class_belief.set(n->label_prior_L);
            n->answer_turns = b.quarter_turns();
            if (slot) { n->answers = slot->answers; n->carried = slot->carried; n->existence = slot->existence; n->class_belief = slot->class_belief; }
            slot = std::move(n);
            restate(*slot);
        }
        Inst& in = *slot;
        const double novelty = 1.0 - rho_cam;
        if (measured) weigh_update(in, novelty);
        const float lambda = class_log_evidence(b.size_likelihood(), prior, p.plaus.class_alt_std_m);
        const float said = weigh_class(in, lambda, measured, novelty);
        if (measured) in.class_lambda = lambda;
        const float L_cls = class_factor_step({in.class_lambda}, {1.0f}, prior.p_label_true, 0.0f, {}, {said})[0].L_cls;
        if (in.answers.any()) in.class_belief.set(L_cls);
        if (h.unexplained() >= float(after_unexplained) - 1e-4f)              // 1e-4: the float sum of one view's shares
            for (auto& a : answers)
                if (a.node == id and not a.given)
                {
                    a.given = true;
                    a.refused = not apply_answer(in, a.report, {nats, c.stamp_ms, c.own_class, prior});
                }
        if (not in.answers.any()) return;
        const auto *cls = in.answers.get(rc::ask::Asked::cls), *ex = in.answers.get(rc::ask::Asked::existence);
        const bool denied = (cls and not cls->yes) or (ex and not ex->yes);
        const bool kept = class_keep(in.class_belief.logodds()) and not denied;
        if (on_row) on_row(row(id, in, h, lambda, kept, c));
        if (kept) return;
        gone.insert(id);
        if (denied) denials.push_back({room_name(c.room), merge_track(View{{&b}, b, true}, p)});
    }
    // A merge, the replay's or the live run's: the answers go with the object.
    void merged(std::uint64_t keep, std::uint64_t drop, std::map<std::uint64_t, rc::ask::BeliefHistory>& histories)
    {
        Inst* d = find(drop);
        if (d == nullptr or not d->answers.any()) return;
        auto& k = insts_[keep];
        if (not k)
        {   // a survivor with no replayed belief yet: it carries them
            k = std::make_unique<Inst>(Inst{.ai2_belief = none_, .history = histories[keep], .ai2_initialized = false});
            k->node_name = std::to_string(keep);
            k->label_prior_L = d->label_prior_L;
        }
        take_answers(*k, carried_of(*d));
        k->births_on_it = std::max(k->births_on_it, d->births_on_it);
        if (gone.contains(drop)) gone.insert(keep);
    }
    // One birth the replay decided at `xy`: on which answered object's footprint does it fall?
    void birth(const Eigen::Vector2f& xy, std::uint64_t room)
    {
        for (const auto& n : denials)
            if (n.room == room_name(room) and inside(xy, n.where.mu, n.where.yaw, n.where.w, n.where.h)) ++births_on_denied;
        for (auto& [id, in] : insts_)
            if (in and in->ai2_initialized and in->answers.any() and not gone.contains(id))
            {
                const auto& s = in->ai2_belief.state();
                if (inside(xy, {s.cx, s.cy}, s.yaw, s.w, s.h)) ++in->births_on_it;
            }
    }

private:
    static bool inside(const Eigen::Vector2f& xy, const Eigen::Vector2f& c, float yaw, float w, float h)
    { const Eigen::Vector2f l = Eigen::Rotation2Df(-yaw) * (xy - c); return std::abs(l.x()) <= 0.5f * w and std::abs(l.y()) <= 0.5f * h; }
    struct View { struct { const CountableBelief* b; const CountableBeliefState& state() const { return b->state(); } } model; const CountableBelief& ai2_belief; bool ai2_initialized; };
    std::string row(std::uint64_t id, const Inst& in, const rc::ask::BeliefHistory& h, float lambda, bool kept, const Cycle& c) const
    {
        using rc::ask::Asked;
        const auto& s = in.ai2_belief.state();
        const auto L = [&](Asked q) { const auto* a = in.answers.get(q); return a ? a->log_odds : std::numeric_limits<double>::quiet_NaN(); };
        std::string contested;
        for (const auto [q, n] : {std::pair{Asked::existence, 'e'}, {Asked::cls, 'c'}, {Asked::w, 'w'}, {Asked::d, 'd'}, {Asked::h, 'h'}, {Asked::pose, 'p'}})
            if (in.answers.contested(q)) contested += n;
        return std::format("{},{},{:.3f},{},{},{},{},{},{},{},{},{:d},{:d},{:d},{:d},{},{},{},{},{},{},{},{},{},{},{:d},{}\n", c.stamp_ms, c.cycle, c.t_s, id,
                           in.node_name, s.cx, s.cy, s.yaw, s.w, s.h, s.H, in.answers.has(Asked::w), in.answers.has(Asked::d), in.answers.has(Asked::h),
                           in.answers.has(Asked::pose), L(Asked::w), L(Asked::d), L(Asked::h), L(Asked::cls), L(Asked::existence),
                           contested.empty() ? "-" : contested, h.views(), h.unexplained(), lambda, in.class_belief.logodds(), kept, in.births_on_it);
    }
    std::map<std::uint64_t, std::unique_ptr<Inst>> insts_;
    CountableBelief none_;                               // the belief of an instance that has none
};
}  // namespace rc::countable::trk
