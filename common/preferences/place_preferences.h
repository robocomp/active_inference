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
#include <cmath>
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

enum class Kind { avoid_room, prefer_room, avoid_door, max_speed, max_turn_rate, clearance, slow_near };
inline constexpr Kind all_kinds[] = {Kind::avoid_room, Kind::prefer_room, Kind::avoid_door, Kind::max_speed,
                                     Kind::max_turn_rate, Kind::clearance, Kind::slow_near};
constexpr bool is_motion_kind(Kind k) { return k >= Kind::max_speed; }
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
    float value = 0.f;             ///< motion kinds: m/s (max_speed, slow_near), rad/s (max_turn_rate), m (clearance)
    float radius = 0.f;            ///< slow_near: the distance (m) over which the slow-down fades
    /// clearance / slow_near as read from the working graph: `target` is then the LIVE node's name ("" when not live) and this is
    /// the remembered object's uid (the claim's "mem:<uid>"), the stable identity. 0 = not set (claims, place kinds).
    std::uint64_t object_uid = 0;
};

/// The one rule for a motion preference's numbers, wherever they come from (decode_claim, the working graph): the value is
/// a divisor of every motion cost (tol·v_pref, tol·d) and slow_near's radius scales its fade, so both must be finite and
/// strictly positive. A zero would give a NaN density or a 0 m/s ceiling. Place kinds carry no numbers: always valid.
inline bool motion_values_valid(const PlacePreference& p)
{
    if (not is_motion_kind(p.kind)) return true;
    if (not (std::isfinite(p.value) and p.value > 0.f)) return false;
    return p.kind != Kind::slow_near or (std::isfinite(p.radius) and p.radius > 0.f);
}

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
        case Kind::max_speed: return "max_speed";
        case Kind::max_turn_rate: return "max_turn_rate";
        case Kind::clearance: return "clearance";
        case Kind::slow_near: return "slow_near";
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
    for (const Kind k : all_kinds) if (kind_name(k) == s) return k;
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
    std::string s = std::format("{}|{}|{}|{}", kind_name(p.kind), p.target, level_name(p.level), scope_name(p.scope));
    if (is_motion_kind(p.kind)) s += std::format("|{}", p.value);
    if (p.kind == Kind::slow_near) s += std::format("|{}", p.radius);
    return s;
}

/// A finite float parsed locale-independently; nullopt for anything else.
inline std::optional<float> parse_float(std::string_view s)
{
    float x = 0.f;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), x);
    if (s.empty() or ec != std::errc{} or p != s.data() + s.size() or not std::isfinite(x)) return std::nullopt;
    return x;
}

/// The claim value back; nullopt for anything that is not four known fields with a target (place kinds), plus a value
/// (motion kinds), plus a radius (slow_near only).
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
    if (f.size() < 4 or f.size() > 6 or f[1].empty()) return std::nullopt;
    const auto k = parse_kind(f[0]);
    const auto l = parse_level(f[2]);
    const auto s = parse_scope(f[3]);
    if (not k or not l or not s) return std::nullopt;
    if (f.size() == 6 and *k != Kind::slow_near) return std::nullopt;
    if (*k == Kind::slow_near and f.size() != 6) return std::nullopt;
    if (is_motion_kind(*k) and f.size() < 5) return std::nullopt;
    PlacePreference p{.kind = *k, .target = std::string(f[1]), .level = *l, .scope = *s};
    if (f.size() >= 5)
    {
        const auto v = parse_float(f[4]);
        if (not v) return std::nullopt;
        p.value = *v;
    }
    if (f.size() == 6)
    {
        const auto r = parse_float(f[5]);
        if (not r) return std::nullopt;
        p.radius = *r;
    }
    if (not motion_values_valid(p)) return std::nullopt;   // the costs divide by the value; a zero radius would make the fade a hard step
    return p;
}

/// The key "forget that" uses: "pref:avoid_room:room_3".
inline std::string pref_key(Kind k, std::string_view target) { return std::format("pref:{}:{}", kind_name(k), target); }

/// The key a preference is forgotten by: its place, by the stable identity when the graph carries one ("mem:<uid>" for a
/// clearance / slow_near, whose `target` is only the live node's name), else by its target.
inline std::string pref_identity_key(const PlacePreference& p)
{
    return p.object_uid != 0 ? pref_key(p.kind, std::format("mem:{}", p.object_uid)) : pref_key(p.kind, p.target);
}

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
            case Kind::max_speed: case Kind::max_turn_rate: case Kind::clearance: case Kind::slow_near:
                break;   // motion preferences: motion_preferences.h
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
    std::string target = p.target.empty() and p.object_uid != 0 ? std::string("a remembered object") : p.target;
    if (const auto it = room_names.find(p.target); it != room_names.end()) target += std::format(" (\"{}\")", it->second);
    const std::string_view how = p.level == Level::never ? "never" : p.level == Level::dont ? "do not" : "rather not";
    switch (p.kind)
    {
        case Kind::avoid_room: return std::format("{} go into {}", how, target);
        case Kind::avoid_door: return std::format("{} use {}", how, target);
        case Kind::prefer_room:
            return std::format("{} stay in {}", p.level == Level::never ? "always" : p.level == Level::dont ? "please" : "rather", target);
        case Kind::max_speed: return std::format("move no faster than {:.2f} m/s ({})", p.value, level_name(p.level));
        case Kind::max_turn_rate: return std::format("turn no faster than {:.2f} rad/s ({})", p.value, level_name(p.level));
        case Kind::clearance: return std::format("keep about {:.2f} m from {} ({})", p.value, target, level_name(p.level));
        case Kind::slow_near:
            return std::format("near {} move no faster than {:.2f} m/s, within about {:.1f} m ({})", target, p.value, p.radius,
                               level_name(p.level));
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
