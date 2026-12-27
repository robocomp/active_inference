#include "human.h"
#include "repertory.h"
#include "../../language_agent/src/name_norm.h"   // ONE rule for names the person uses (chat and memory)

#include <algorithm>
#include <cctype>
#include <charconv>
#include <ranges>

namespace ltom
{
std::optional<ClaimKind> parse_claim_kind(std::string_view s)
{
    if (s == "name") return ClaimKind::name;
    if (s == "owns") return ClaimKind::owns;
    if (s == "disowns") return ClaimKind::disowns;
    if (s == "moved") return ClaimKind::moved;
    if (s == "forget") return ClaimKind::forget;
    if (s == "names") return ClaimKind::names;
    if (s == "names_room") return ClaimKind::names_room;
    if (s == "prefers") return ClaimKind::prefers;
    if (s == "observes") return ClaimKind::observes;
    return std::nullopt;
}

const char* claim_kind_name(ClaimKind k)
{
    switch (k)
    {
        case ClaimKind::name: return "name";
        case ClaimKind::owns: return "owns";
        case ClaimKind::disowns: return "disowns";
        case ClaimKind::moved: return "moved";
        case ClaimKind::forget: return "forget";
        case ClaimKind::names: return "names";
        case ClaimKind::names_room: return "names_room";
        case ClaimKind::prefers: return "prefers";
        case ClaimKind::observes: return "observes";
    }
    return "name";
}

std::optional<std::string> HumanBook::name() const
{
    if (human_.names.empty()) return std::nullopt;
    return human_.names.back().value;
}

std::vector<const Ownership*> HumanBook::owned() const
{
    std::vector<const Ownership*> out;
    for (const auto& o : human_.things)
        if (not o.retracted.has_value()) out.push_back(&o);
    return out;
}

std::string name_norm(std::string_view s) { return rc::chat::norm_name(s); }

rc::reported::Reliability family_reliability(std::span<const ReportRecord> reports, rc::reported::Family f)
{
    std::vector<double> outcomes;
    for (const auto& r : reports)
        if (r.outcome.has_value() and rc::reported::family_of(r.report.predicate) == f) outcomes.push_back(*r.outcome);
    return rc::reported::reliability(outcomes, f);
}

std::optional<std::string> HumanBook::given_name(Target t, std::uint64_t id) const
{
    for (const auto& g : human_.given | std::views::reverse)
        if (g.target == t and g.id == id) return g.value.empty() ? std::nullopt : std::optional<std::string>(g.value);
    return std::nullopt;
}

std::map<std::uint64_t, std::string> HumanBook::given_names(Target t) const
{
    std::map<std::uint64_t, std::string> out;
    for (const auto& g : human_.given)
        if (g.target == t)
        {
            if (g.value.empty()) out.erase(g.id);
            else out[g.id] = g.value;
        }
    return out;
}

std::vector<rc::pref::PlacePreference> HumanBook::active_preferences() const
{
    std::vector<rc::pref::PlacePreference> out;
    for (const auto& r : human_.preferences | std::views::reverse)   // newest first: the latest per place wins
    {
        const bool seen = std::ranges::any_of(out, [&](const rc::pref::PlacePreference& p)
                                              { return p.kind == r.pref.kind and p.target == r.pref.target; });
        if (seen) continue;
        out.push_back(r.pref);   // a retracted latest record still claims its place, so an older one does not revive
    }
    std::erase_if(out, [&](const rc::pref::PlacePreference& p)
                  {
                      const auto it = std::ranges::find_if(human_.preferences | std::views::reverse, [&](const PrefRecord& r)
                                                           { return r.pref.kind == p.kind and r.pref.target == p.target; });
                      return it->retracted.has_value();
                  });
    std::ranges::reverse(out);
    return out;
}

void HumanBook::drop_session_preferences()
{
    const auto n = std::erase_if(human_.preferences, [](const PrefRecord& r) { return r.pref.scope == rc::pref::Scope::now; });
    if (n > 0) dirty_ = true;
}

Belief& HumanBook::belief(std::string_view key)
{
    const auto it = std::ranges::find(human_.beliefs, key, &Belief::key);
    if (it != human_.beliefs.end()) return *it;
    human_.beliefs.push_back(Belief{std::string(key), {}, {}});
    return human_.beliefs.back();
}

Answer HumanBook::apply(const Claim& c, Repertory& r, std::int64_t now_ms)
{
    // The chat leaves its claim up until it sees the answer, so LTOM reads the same claim every cycle: same stamp,
    // same answer, nothing re-applied.
    if (last_ and last_->stamp == c.stamp) return *last_;

    const Said said{now_ms, c.words};
    auto answer = [&](std::string text) { last_ = Answer{c.stamp, std::move(text)}; return *last_; };
    auto live = std::ranges::find_if(human_.things, [&](const Ownership& o)
                                     { return o.object_uid == c.object_uid and not o.retracted.has_value(); });
    switch (c.kind)
    {
        case ClaimKind::name:
            if (c.value.empty()) return answer("rejected: no name");
            human_.names.push_back(NameRecord{c.value, said});
            dirty_ = true;
            return answer("recorded");
        case ClaimKind::owns:
        {
            const auto e = r.entries().find(c.object_uid);
            if (e == r.entries().end()) return answer("rejected: I have no memory of that object");
            if (live != human_.things.end()) return answer("recorded");
            human_.things.push_back(Ownership{c.object_uid, e->second.cls, e->second.name, said, std::nullopt});
            dirty_ = true;
            return answer("recorded");
        }
        case ClaimKind::disowns:
            if (live == human_.things.end()) return answer("rejected: it was not yours");
            live->retracted = said;
            dirty_ = true;
            return answer("recorded");
        case ClaimKind::moved:
        {
            const auto colon = c.value.find(':');
            const std::string_view verdict = std::string_view(c.value).substr(0, colon);
            std::uint64_t q = 0;
            if (colon == std::string::npos) return answer("rejected: the answer names no question");
            const char* first = c.value.data() + colon + 1;
            const char* last = c.value.data() + c.value.size();
            if (const auto [p, ec] = std::from_chars(first, last, q); ec != std::errc{} or p != last)
                return answer("rejected: the answer names no question");
            if (verdict != "yes" and verdict != "no" and verdict != "unknown") return answer("rejected: not a yes, a no or an I don't know");
            if (not r.close_question(c.object_uid, q)) return answer("rejected: that question is no longer open");
            if (verdict == "yes")
            {
                r.confirm_link(c.object_uid);
                belief("moves_things").records.push_back(BeliefRecord{said, true, c.object_uid});
                belief("gets_moved:" + std::to_string(c.object_uid)).records.push_back(BeliefRecord{said, true, c.object_uid});
            }
            else if (verdict == "no")
            {
                r.cut_link(c.object_uid, now_ms, c.words.empty() ? std::string("no") : c.words);
                belief("moves_things").records.push_back(BeliefRecord{said, false, c.object_uid});
            }
            dirty_ = true;
            return answer("recorded");
        }
        case ClaimKind::names:
        case ClaimKind::names_room:
        {
            const Target t = c.kind == ClaimKind::names ? Target::object : Target::room;
            const auto e = r.entries().find(c.object_uid);
            if (t == Target::object and e == r.entries().end()) return answer("rejected: I have no memory of that object");
            const std::string what = t == Target::object ? e->second.name : "room_" + std::to_string(c.object_uid);
            if (c.value.empty())
            {
                if (not given_name(t, c.object_uid).has_value()) return answer("rejected: " + what + " has no name to forget");
            }
            else
                for (const auto& [id, v] : given_names(t))
                    if (id != c.object_uid and name_norm(v) == name_norm(c.value))
                    {
                        std::string other = "room_" + std::to_string(id);
                        if (t == Target::object)
                            if (const auto o = r.entries().find(id); o != r.entries().end()) other = o->second.name;
                        return answer("rejected: \"" + v + "\" is already the name of " + other);
                    }
            if (given_name(t, c.object_uid) == std::optional<std::string>(c.value)) return answer("recorded");
            human_.given.push_back(GivenName{t, c.object_uid, c.value, said});
            dirty_ = true;
            return answer("recorded");
        }
        case ClaimKind::prefers:
        {
            auto p = rc::pref::decode_claim(c.value);
            if (not p.has_value()) return answer("rejected: I did not understand that preference");
            p->words = c.words;
            p->said_ms = now_ms;
            human_.preferences.push_back(PrefRecord{*p, said, std::nullopt});
            dirty_ = true;
            return answer("recorded");
        }
        case ClaimKind::observes:
        {
            const auto rep = rc::reported::decode_claim(c.value);
            if (not rep.has_value()) return answer("rejected: I did not understand that report");
            // One open report per (family, question; the target, except for the answers): the newer statement replaces the older open one, closed unscored.
            for (auto& r : human_.reports)
                if (is_open(r) and r.stamp != c.stamp and rc::reported::question_of(r.report) == rc::reported::question_of(*rep)
                    and rc::reported::family_of(r.report.predicate) == rc::reported::family_of(rep->predicate))
                    r.superseded_by = c.stamp;
            human_.reports.push_back(ReportRecord{*rep, said, std::nullopt, c.stamp});
            dirty_ = true;
            return answer("recorded");
        }
        case ClaimKind::forget:
        {
            if (c.value.starts_with("pref:"))
            {
                // every record of that place: an older one must not come back when a later "for now" one ends
                bool any = false;
                for (auto& r : human_.preferences)
                    if (rc::pref::pref_key(r.pref.kind, r.pref.target) == c.value and not r.retracted.has_value())
                    {
                        r.retracted = said;
                        any = true;
                    }
                if (not any) return answer("rejected: I had no such preference");
                dirty_ = true;
                return answer("recorded");
            }
            const auto it = std::ranges::find(human_.beliefs, c.value, &Belief::key);
            if (it == human_.beliefs.end()) return answer("rejected: I had not learned that");
            it->records.clear();
            it->forgotten.push_back(said);
            dirty_ = true;
            return answer("recorded");
        }
    }
    return answer("rejected: unknown claim");
}

bool HumanBook::score_report(std::uint64_t stamp, double outcome)
{
    if (stamp == 0) return false;
    for (auto& r : human_.reports)
        if (r.stamp == stamp)
        {
            if (not is_open(r)) return false;   // scored already, or superseded (closed unscored)
            r.outcome = static_cast<float>(outcome);
            dirty_ = true;
            return true;
        }
    return false;
}

void HumanBook::set(Human h)
{
    human_ = std::move(h);
    dirty_ = false;
}
}
