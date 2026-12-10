#pragma once
/*
 * common/preferences/place_preferences.h — WHERE THE PERSON WANTS THE ROBOT TO BE, as a prior preference over outcomes
 * (2026-12-08, docs/superpowers/specs/2026-12-08-person-preferences-design.md, step 1: place preferences).
 *
 * The person says "never go into the bathroom" / "rather not use door_2" / "prefer room_1" in the chat, confirms it on a
 * card, and LTOM keeps it. Every chooser (the affordance contest, route search, the planner's check) then adds the
 * preference's COST in nats to an action that would put the robot where the preference says it should not be:
 * −log p(o) of that outcome under the person's preference. It is never a filter: a large enough gain still wins a
 * "rather not", and a "never" is a cost no live gain reaches, not a wall in code.
 *
 * Header-only, stdlib only, pure (no DSR): the graph reader is preference_graph.h.
 */

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rc::pref
{

enum class Kind { avoid_room, prefer_room, avoid_door };
enum class Level { rather, dont, never };
enum class Scope { now, always };

struct PlacePreference
{
    Kind kind = Kind::avoid_room;
    std::string target{};          ///< room_<key> for the room kinds; a door's name for avoid_door
    Level level = Level::dont;
    Scope scope = Scope::always;
    std::string words{};           ///< the person's own words
    std::int64_t said_ms = 0;      ///< when they said it (epoch ms)
};

/// The precision of each strength the person can say, in nats: the cost of finding itself where the preference says
/// not to be. ★MODEL CONSTANTS (flagged, CLAUDE.md): argued against the live epistemic gains, which run 0.1–5 nats per
/// offer. "rather" (1) loses to a middling gain; "dont" (5) loses only to the largest gains; "never" (20) to no live
/// gain at all — e^-20 is the prior probability the person allows of finding the robot there. Shown on the chat's card,
/// so the person confirms the number, never the LLM alone.
constexpr float precision_nats(Level l)
{
    switch (l)
    {
        case Level::rather: return 1.f;
        case Level::dont: return 5.f;
        case Level::never: return 20.f;
    }
    return 5.f;
}

constexpr std::string_view kind_name(Kind k)
{
    switch (k)
    {
        case Kind::avoid_room: return "avoid_room";
        case Kind::prefer_room: return "prefer_room";
        case Kind::avoid_door: return "avoid_door";
    }
    return "avoid_room";
}
constexpr std::string_view level_name(Level l)
{
    switch (l)
    {
        case Level::rather: return "rather";
        case Level::dont: return "dont";
        case Level::never: return "never";
    }
    return "dont";
}
constexpr std::string_view scope_name(Scope s) { return s == Scope::now ? "now" : "always"; }

inline std::optional<Kind> parse_kind(std::string_view s)
{
    for (const Kind k : {Kind::avoid_room, Kind::prefer_room, Kind::avoid_door}) if (kind_name(k) == s) return k;
    return std::nullopt;
}
inline std::optional<Level> parse_level(std::string_view s)
{
    for (const Level l : {Level::rather, Level::dont, Level::never}) if (level_name(l) == s) return l;
    return std::nullopt;
}
inline std::optional<Scope> parse_scope(std::string_view s)
{
    if (s == "now") return Scope::now;
    if (s == "always") return Scope::always;
    return std::nullopt;
}

/// The claim value the chat posts (human_claim kind `prefers`): "avoid_room|room_3|never|always".
inline std::string encode_claim(const PlacePreference& p)
{
    return std::format("{}|{}|{}|{}", kind_name(p.kind), p.target, level_name(p.level), scope_name(p.scope));
}

/// The claim value back; nullopt for anything that is not exactly four known fields with a target.
inline std::optional<PlacePreference> decode_claim(std::string_view v)
{
    std::vector<std::string_view> f;
    for (std::size_t start = 0;;)
    {
        const std::size_t bar = v.find('|', start);
        f.push_back(v.substr(start, bar == std::string_view::npos ? std::string_view::npos : bar - start));
        if (bar == std::string_view::npos) break;
        start = bar + 1;
    }
    if (f.size() != 4 or f[1].empty()) return std::nullopt;
    const auto k = parse_kind(f[0]);
    const auto l = parse_level(f[2]);
    const auto s = parse_scope(f[3]);
    if (not k or not l or not s) return std::nullopt;
    return PlacePreference{.kind = *k, .target = std::string(f[1]), .level = *l, .scope = *s};
}

/// The key "forget that" uses: "pref:avoid_room:room_3".
inline std::string pref_key(Kind k, std::string_view target) { return std::format("pref:{}:{}", kind_name(k), target); }

/// The room key of "room_3" (3); nullopt for anything else. Rooms are matched by key (a live room node's room_id),
/// never by node name.
inline std::optional<std::uint64_t> room_key_of(std::string_view room)
{
    if (not room.starts_with("room_") or room.size() == 5) return std::nullopt;
    std::uint64_t k = 0;
    const auto [p, ec] = std::from_chars(room.data() + 5, room.data() + room.size(), k);
    if (ec != std::errc{} or p != room.data() + room.size()) return std::nullopt;
    return k;
}

/// Where an action ends: the room it puts the robot in (a live room's room_id; nullopt = unknown) and the doors it
/// involves (the doors on an affordance's parent chain, or the doors a route crosses).
struct Place
{
    std::optional<std::uint64_t> room_key{};
    std::vector<std::string> doors{};
    std::vector<std::uint64_t> beyond{};   ///< rooms on the far side of those doors: a door's offers lead into them
};

/// The preferences' cost of ending at `where`, in nats.
/// avoid_room: its precision when the room is the avoided one, or the avoided room lies beyond a door of the action
///   (crossing it leads there) — once per preference.
/// prefer_room: ALL prefer_room preferences are one preference "be in one of these rooms": nothing when the room is
///   any of them, else the strongest one's precision; nothing when the room is unknown.
/// avoid_door: its precision per matching door.
inline float place_cost_nats(std::span<const PlacePreference> prefs, const Place& where)
{
    float c = 0.f;
    bool in_preferred = false;
    float prefer_w = 0.f;
    for (const auto& p : prefs)
    {
        const float w = precision_nats(p.level);
        switch (p.kind)
        {
            case Kind::avoid_room:
            {
                const auto k = room_key_of(p.target);
                if (not k) break;
                const bool here = where.room_key == k;
                const bool ahead = std::ranges::find(where.beyond, *k) != where.beyond.end();
                if (here or ahead) c += w;
                break;
            }
            case Kind::prefer_room:
                if (room_key_of(p.target) == where.room_key and where.room_key.has_value()) in_preferred = true;
                prefer_w = std::max(prefer_w, w);
                break;
            case Kind::avoid_door:
                for (const auto& d : where.doors) if (d == p.target) c += w;
                break;
        }
    }
    if (where.room_key.has_value() and not in_preferred) c += prefer_w;
    return c;
}

/// The keys of the rooms beyond `doors` (Place::beyond): for each remembered passage whose live door or id is one of
/// them, its room that is not `near` (both rooms when `near` is unknown). `Passages`: a range of {id, room_a, room_b,
/// live_door} — rc::topo::TopoPassageInfo (the LTSM topology).
template <class Passages>
std::vector<std::uint64_t> far_room_keys(const Passages& passages, const std::vector<std::string>& doors,
                                         std::optional<std::uint64_t> near)
{
    std::vector<std::uint64_t> out;
    const auto add = [&](const std::string& room)
    {
        const auto k = room_key_of(room);
        if (k and k != near and std::ranges::find(out, *k) == out.end()) out.push_back(*k);
    };
    for (const auto& p : passages)
    {
        const bool named = std::ranges::find(doors, p.id) != doors.end()
                        or (p.live_door and std::ranges::find(doors, *p.live_door) != doors.end());
        if (not named) continue;
        add(p.room_a);
        add(p.room_b);
    }
    std::ranges::sort(out);
    return out;
}

/// "never go into room_3 (\"bathroom\")" — one preference in words, for the STATE and the chat.
inline std::string preference_words(const PlacePreference& p, const std::map<std::string, std::string>& room_names)
{
    std::string target = p.target;
    if (const auto it = room_names.find(p.target); it != room_names.end()) target += std::format(" (\"{}\")", it->second);
    const std::string_view how = p.level == Level::never ? "never" : p.level == Level::dont ? "do not" : "rather not";
    switch (p.kind)
    {
        case Kind::avoid_room: return std::format("{} go into {}", how, target);
        case Kind::avoid_door: return std::format("{} use {}", how, target);
        case Kind::prefer_room:
            return std::format("{} stay in {}", p.level == Level::never ? "always" : p.level == Level::dont ? "please" : "rather", target);
    }
    return target;
}

/// The STATE line: "preferences: never go into room_3 (\"bathroom\"); rather not use door_2". "" when none.
inline std::string preferences_line(std::span<const PlacePreference> prefs, const std::map<std::string, std::string>& room_names)
{
    std::string items;
    for (const auto& p : prefs) items += (items.empty() ? "" : "; ") + preference_words(p, room_names);
    return items.empty() ? std::string{} : "preferences: " + items;
}

}   // namespace rc::pref
