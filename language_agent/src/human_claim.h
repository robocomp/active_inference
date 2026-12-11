#pragma once
/*
 * human_claim.h — the chat side of the human-at-the-chat protocol (spec 2026-11-11-human-model), pure parts.
 * A claim (my name is …, that is my chair, that is not my chair) is shown to the person as a read-back card and
 * posted on chat_intention ONLY after their yes; ltom_agent records it and answers on human_1. Nothing here stores.
 */

#include <cctype>
#include <cmath>
#include <chrono>
#include <charconv>
#include <map>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "object_facts.h"
#include "human_refs.h"
#include "name_norm.h"
#include "../../common/preferences/place_preferences.h"
#include "../../common/preferences/motion_preferences.h"

namespace rc::chat
{

/// How long the chat waits for LTOM's answer before telling the person nothing was stored. An OPERATIONAL timeout
/// (LTOM not running), not a modelling threshold — flagged as such in the spec (call 3).
constexpr std::int64_t kClaimAnswerWaitMs = 5000;

struct HumanClaim
{
    std::string kind;            ///< "name" | "owns" | "disowns" | "moved" (answer to a moved-object question) | "forget"
                                 ///< | "names" | "names_room" | "prefers" (value = rc::pref::encode_claim)
    std::string value{};         ///< the name, for kind name
    std::uint64_t uid = 0;       ///< object_uid, for owns / disowns
    std::string words{};         ///< the person's own words
};

/// "chair_34, the magenta one ahead" / "chair_35, to the right" — the robot's own words for a perceived object.
inline std::string object_words(const ObjectFact& o)
{
    const std::string where = o.bearing_deg.has_value() ? bearing_words(*o.bearing_deg) : std::string{};
    if (not o.color_name.empty())
        return std::format("{}, the {} one{}", o.name, o.color_name, where.empty() ? "" : " " + where);
    return where.empty() ? o.name : std::format("{}, {}", o.name, where);
}

/// "chair_36, the yellow one I remember in room_2" — for an object only the long-term memory has.
inline std::string remembered_words(const RememberedObject& o)
{
    const std::string room = o.room.empty() ? std::string{} : " in " + o.room;
    return o.color_name.empty() ? std::format("{}, the one I remember{}", o.name, room)
                                : std::format("{}, the {} one I remember{}", o.name, o.color_name, room);
}

/// What the controller can do (config [Motion]; mirrors its MaxAdvSpeed / MaxRotSpeed): the card says so when a stated value is above it.
struct MotionRef { float speed_mps = 0.6f; float turn_rps = 1.0f; };

/// "go slower" with no number: this fraction of the reference. Every number reaches the card, so the person confirms it.
inline float slower_value(rc::pref::Kind k, const MotionRef& ref, float fraction)
{
    return fraction * (k == rc::pref::Kind::max_turn_rate ? ref.turn_rps : ref.speed_mps);
}

/// A motion preference in words, WITH its numbers: the stated value and v* = v(1 + tolerance), the speed the cost settles on
/// (rc::pref::preferred_speed). A value above the reference is kept; the card says what I will do instead.
/// object_words: the object as owns describes it ("chair_36, the yellow one"), for clearance and slow_near.
inline std::string motion_words(const rc::pref::PlacePreference& p, const std::string& object_words, const MotionRef& ref)
{
    using rc::pref::Kind;
    const bool turn = p.kind == Kind::max_turn_rate;
    const char* unit = turn ? "rad/s" : "m/s";
    const float machine = turn ? ref.turn_rps : ref.speed_mps;
    const std::string_view quote = p.level == rc::pref::Level::never ? "never" : p.level == rc::pref::Level::dont ? "please don't" : "rather not";
    if (p.kind == Kind::clearance)
        return std::format("You want me to keep about {:.2f} m from {}; when it saves time I may come as close as {:.2f} m (\"{}\")",
                           p.value, object_words, p.value * (1.f - rc::pref::overshoot_tolerance(p.level)), quote);
    std::string subject;
    switch (p.kind)
    {
        case Kind::max_turn_rate: subject = "turn no faster than"; break;
        case Kind::slow_near: subject = std::format("near {} move no faster than", object_words); break;
        default: subject = "move no faster than"; break;
    }
    std::string s = std::format("You want me to {} {:.2f} {}", subject, p.value, unit);
    if (p.kind == Kind::slow_near) s += std::format(", within about {:.1f} m", p.radius);
    if (p.value > machine)
        return s + std::format("; that is above what I can do ({:.2f} {}); I will stay at {:.2f} {}", machine, unit, machine, unit);
    return s + std::format("; when it saves time I may go up to {:.2f} {} (\"{}\")",
                           rc::pref::preferred_speed(p.value, p.level, machine), unit, quote);
}

/// Clearance has no default distance (a speed fraction is not a distance): with none said the chat asks.
inline std::string clearance_distance_question(const std::string& object_words)
{
    return std::format("How far from {} should I keep?", object_words);
}

/// The card's question. Answered by a plain yes, or by anything else (which cancels it).
inline std::string claim_readback(const HumanClaim& c, const std::string& what)
{
    if (c.kind == "prefers")   // what = rc::pref::preference_words; the precision is shown, so the person confirms it
        if (const auto p = rc::pref::decode_claim(c.value))
        {
            if (rc::pref::is_motion_kind(p->kind))   // what = motion_words, which already carries the numbers
                return std::format("{}. Keep it {}?", what, p->scope == rc::pref::Scope::always ? "always" : "for now");
            std::string w = what;
            if (not w.empty()) w[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(w[0])));
            const float nats = rc::pref::precision_nats(p->level);
            return std::format("{}, {}? (cost {:g} nat{})", w, p->scope == rc::pref::Scope::always ? "always" : "for now", nats,
                               nats == 1.f ? "" : "s");
        }
    if (c.kind == "name") return std::format("Your name is {}?", c.value);
    if (c.kind == "forget") return std::format("Forget that {}?", what);
    if (c.kind == "disowns") return std::format("{}, is NOT yours?", what);
    if (c.kind == "names" or c.kind == "names_room")
        return c.value.empty() ? std::format("Forget the name of {}?", what) : std::format("Call {}, \"{}\"?", what, c.value);
    return std::format("{}, is yours?", what);
}

/// What the chat says when LTOM answers "recorded".
inline std::string claim_recorded_words(const HumanClaim& c, const std::string& object_name)
{
    if (c.kind == "prefers")
        if (const auto p = rc::pref::decode_claim(c.value))
        {
            const bool firm = p->level != rc::pref::Level::rather;
            switch (p->kind)
            {
                case rc::pref::Kind::avoid_room:
                    return firm ? std::format("I will not go into {} unless you ask me to.", p->target)
                                : std::format("I will avoid {} when I can.", p->target);
                case rc::pref::Kind::avoid_door:
                    return firm ? std::format("I will not use {} unless you ask me to.", p->target)
                                : std::format("I will avoid {} when I can.", p->target);
                case rc::pref::Kind::prefer_room: return std::format("I will stay in {} when I can.", p->target);
                default: return std::format("I will remember: {}.", rc::pref::preference_words(*p, {}));
            }
        }
    if (c.kind == "name") return std::format("I will remember that your name is {}.", c.value);
    if (c.kind == "forget") return std::format("I have forgotten that {}.", object_name);
    if (c.kind == "names" or c.kind == "names_room")
        return c.value.empty() ? std::format("I have forgotten the name of {}.", object_name)
                               : std::format("I will call {} \"{}\".", object_name, c.value);
    if (c.kind == "moved")   // changed object: object_name = the remembered object asked about
    {
        if (c.value.starts_with("yes:")) return std::format("Thank you. I will remember that you moved {}.", object_name);
        if (c.value.starts_with("no:"))
            return std::format("Then it is a different one, and {} is gone from that room. I will remember that.", object_name);
        return std::format("All right: I will keep my guess that it is {}, moved.", object_name);
    }
    return std::format("I will remember that {} is {}yours.", object_name, c.kind == "disowns" ? "not " : "");
}

/// "Which one do you mean: a, b, or c?"
inline std::string which_question(const std::vector<std::string>& described)
{
    std::string s = "Which one do you mean: ";
    for (std::size_t i = 0; i < described.size(); ++i)
        s += (i == 0 ? "" : (i + 1 == described.size() ? ", or " : ", ")) + described[i];
    return s + "?";
}

/// What a claim is about. owns: "that"/"this"/"that chair"/"the magenta one"/"my chair" all mean what the person sees
/// (in view, named lately, the last approach target), leaving out what they already own; a name ("chair_34") is that
/// object. disowns "my chair": their owned objects of the class. Every candidate is described by its UID. More than
/// one = the caller asks which (which_question); none = it says it cannot tell.
struct ClaimCandidate { std::string name; std::uint64_t uid = 0; std::string words; };
inline std::vector<ClaimCandidate> claim_candidates(const std::string& kind, std::string object, const HumanFacts& h,
                                                    const std::vector<ObjectFact>& live,
                                                    const std::vector<RememberedObject>& remembered,
                                                    std::span<const std::string> recent_names,
                                                    const std::optional<std::string>& last_target, double half_fov_deg)
{
    std::ranges::transform(object, object.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    while (not object.empty() and object.back() == ' ') object.pop_back();
    while (not object.empty() and object.front() == ' ') object.erase(object.begin());
    const auto describe = [&](std::uint64_t uid, bool is_live) -> std::optional<ClaimCandidate>
    {
        if (is_live)
            if (const auto f = std::ranges::find(live, uid, &ObjectFact::uid); f != live.end()) return ClaimCandidate{f->name, uid, object_words(*f)};
        if (const auto r = std::ranges::find(remembered, uid, &RememberedObject::uid); r != remembered.end())
            return ClaimCandidate{r->name, uid, remembered_words(*r)};
        return std::nullopt;
    };
    std::vector<ClaimCandidate> out;
    const auto cls = my_class(object);
    if (cls.has_value() and (kind == "disowns" or kind == "names"))   // "call my chair …": the one they own
    {
        for (const auto& c : my_candidates(*cls, h, live, remembered))
            if (auto d = describe(c.uid, c.live)) out.push_back(*d);
        return out;
    }
    if (not cls.has_value())   // a name: the person names what they see first, then what is remembered
    {
        if (const auto f = std::ranges::find(live, object, &ObjectFact::name); f != live.end())
            return {ClaimCandidate{f->name, f->uid, object_words(*f)}};
        if (const auto r = std::ranges::find(remembered, object, &RememberedObject::name); r != remembered.end())
            return {ClaimCandidate{r->name, r->uid, remembered_words(*r)}};
    }
    std::string rest = cls.has_value() ? *cls : object;
    for (const std::string_view p : {"that ", "this ", "the ", "esa ", "esta ", "ese ", "este "})
        if (rest.starts_with(p)) { rest = rest.substr(p.size()); break; }
    const auto [colour, what] = split_colour(rest);
    const bool any = what.empty() or what == "that" or what == "this" or what == "it" or what == "one" or what == "eso" or what == "esto";
    const std::string want = any ? std::string{} : normalize_subtype(what);
    std::vector<ObjectFact> pool;
    for (const auto& f : live)
        if ((want.empty() or f.subtype == want) and colour_may_be(f.color_name, colour)
            and not (kind == "owns" and f.uid != 0 and h.owned_uids.contains(f.uid)))
            pool.push_back(f);
    for (const auto& c : that_candidates(pool, recent_names, last_target, half_fov_deg))
        if (auto d = describe(c.uid, true)) out.push_back(*d);
    return out;
}

// ── Given names (2026-12-08): names the person gave to objects (by uid) and rooms (by room node name), kept by LTOM ──

/// The room key of "room_2" (2); nullopt for anything else. LTOM keys a room's name by it. (One parser:
/// place_preferences.h.)
inline std::optional<std::uint64_t> room_key(std::string_view room) { return rc::pref::room_key_of(room); }

/// The internal name of an object's uid: the live object that has it, else the remembered one; "" when neither.
inline std::string name_of_uid(std::uint64_t uid, const std::vector<ObjectFact>& live, const std::vector<RememberedObject>& rem)
{
    if (const auto f = std::ranges::find(live, uid, &ObjectFact::uid); f != live.end()) return f->name;
    if (const auto r = std::ranges::find(rem, uid, &RememberedObject::uid); r != rem.end()) return r->name;
    return {};
}

/// What a name the person gave stands for: a room node name, or an object's internal name (live first, by uid).
/// nullopt when the words are no given name. Compared with norm_name (case, articles, spaces), never translated.
inline std::optional<std::string> resolve_given(std::string_view words, const HumanFacts& h, const std::vector<ObjectFact>& live,
                                                const std::vector<RememberedObject>& rem)
{
    const std::string w = norm_name(words);
    if (w.empty()) return std::nullopt;
    for (const auto& [room, v] : h.room_names)
        if (norm_name(v) == w) return room;
    for (const auto& [uid, v] : h.object_names)
        if (norm_name(v) == w)
            if (std::string n = name_of_uid(uid, live, rem); not n.empty()) return n;
    return std::nullopt;
}

/// Who already has this name (room: `room` true, id = room key; object: id = uid): its internal name, or nullopt when
/// the name is free or already this one's. Rooms and objects are separate name spaces.
inline std::optional<std::string> name_holder(const HumanFacts& h, bool room, std::uint64_t id, std::string_view name,
                                              const std::vector<ObjectFact>& live, const std::vector<RememberedObject>& rem)
{
    const std::string w = norm_name(name);
    if (room)
    {
        for (const auto& [r, v] : h.room_names)
            if (norm_name(v) == w and room_key(r) != std::optional<std::uint64_t>(id)) return r;
        return std::nullopt;
    }
    for (const auto& [uid, v] : h.object_names)
        if (norm_name(v) == w and uid != id)
        {
            const std::string n = name_of_uid(uid, live, rem);
            return n.empty() ? std::string("an object I no longer remember") : n;
        }
    return std::nullopt;
}

/// The room the person's words name: "" / "this room" / "here" = the current room; a name they gave ("the bathroom");
/// otherwise the words normalised ("Room 2" -> room_2). Not checked against the known rooms (the caller does).
inline std::string resolve_room_words(std::string_view words, const HumanFacts& h, std::string_view current_room,
                                      const std::vector<ObjectFact>& live, const std::vector<RememberedObject>& rem)
{
    const std::string n = norm_name(words);
    if (n.empty() or n == "this_room" or n == "here" or n == "esta_habitación" or n == "aquí") return std::string(current_room);
    if (const auto g = resolve_given(words, h, live, rem); g.has_value() and g->starts_with("room_")) return *g;
    return n;
}

/// A door the person names, among the doors the robot knows (live doors and remembered passages' doors): its name;
/// nullopt when none matches (the one name rule, name_norm.h).
inline std::optional<std::string> resolve_door_words(std::string_view words, const std::vector<std::string>& doors)
{
    const std::string n = norm_name(words);
    for (const auto& d : doors) if (norm_name(d) == n) return d;
    return std::nullopt;
}

/// what_i_learned's preferences: one line each with when it was said, their words and the key that forgets it.
/// "" when there are none.
inline std::string preferences_learned_text(const std::vector<rc::pref::PlacePreference>& prefs,
                                            const std::map<std::string, std::string>& room_names)
{
    if (prefs.empty()) return {};
    std::string o = "Where you asked me to go or not to go (forget with the key in brackets):";
    for (const auto& p : prefs)
    {
        const auto day = std::chrono::floor<std::chrono::days>(std::chrono::sys_time<std::chrono::milliseconds>(std::chrono::milliseconds(p.said_ms)));
        o += std::format("\n- {}{}, since {:%F}{} [{}]", rc::pref::preference_words(p, room_names),
                         p.scope == rc::pref::Scope::now ? " (for now)" : "", day,
                         p.words.empty() ? std::string{} : std::format(": \"{}\"", p.words), rc::pref::pref_key(p.kind, p.target));
    }
    return o;
}

/// The STATE line: 'names the person gave: room_2 = "kitchen"; chair_34 = "reading chair"'. "" when there are none.
inline std::string names_line(const HumanFacts& h, const std::vector<ObjectFact>& live, const std::vector<RememberedObject>& rem)
{
    std::string items;
    for (const auto& [room, v] : h.room_names) items += std::format("{}{} = \"{}\"", items.empty() ? "" : "; ", room, v);
    for (const auto& [uid, v] : h.object_names)
        if (const std::string n = name_of_uid(uid, live, rem); not n.empty())
            items += std::format("{}{} = \"{}\"", items.empty() ? "" : "; ", n, v);
    return items.empty() ? std::string{} : "names the person gave: " + items;
}

/// One claim per model round: a second human_claim in the same turn would replace the first card unseen (review I3).
constexpr bool second_claim_this_turn(std::optional<std::uint64_t> pending_card_turn, std::uint64_t user_turn)
{
    return pending_card_turn.has_value() and *pending_card_turn == user_turn;
}

/// A yes with a mission card AND a claim card pending goes to the NEWER card (review focus 1): never both.
enum class YesGoesTo { mission, claim };
constexpr YesGoesTo newer_card_takes_the_yes(std::uint64_t mission_serial, std::uint64_t claim_serial)
{
    return claim_serial > mission_serial ? YesGoesTo::claim : YesGoesTo::mission;
}

constexpr bool claim_answer_overdue(std::int64_t posted_ms, std::int64_t now_ms)
{
    return now_ms - posted_ms > kClaimAnswerWaitMs;
}

}   // namespace rc::chat
