#pragma once
/*
 * common/preferences/preference_graph.h — the person's place preferences as LTOM publishes them on the WORKING graph:
 * one `metaconcept` `ltom_pref_<n>` per active preference (writer: ltom_agent only, ltom_agent/src/pref_publisher.h).
 * Readers (controller, language_agent) poll this on their own thread; no signal is connected.
 */
#include "place_preferences.h"

#include <dsr/api/dsr_api.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace rc::pref
{
inline constexpr std::string_view kNodePrefix = "ltom_pref_";

/// One node → its preference; nullopt for a node whose kind/level/scope is unknown (a newer writer) or has no target.
inline std::optional<PlacePreference> read_preference_node(DSR::DSRGraph& G, const DSR::Node& n)
{
    const auto kind = G.get_attrib_by_name<pref_kind_att>(n);
    const auto target = G.get_attrib_by_name<pref_target_att>(n);
    const auto level = G.get_attrib_by_name<pref_level_att>(n);
    const auto scope = G.get_attrib_by_name<pref_scope_att>(n);
    if (not kind or not target or not level or not scope) return std::nullopt;
    const auto k = parse_kind(kind.value());
    const auto l = parse_level(level.value());
    const auto s = parse_scope(scope.value());
    if (not k or not l or not s or (target.value().empty() and not (*k == Kind::clearance or *k == Kind::slow_near))) return std::nullopt;
    PlacePreference p{.kind = *k, .target = target.value(), .level = *l, .scope = *s};
    if (const auto w = G.get_attrib_by_name<pref_words_att>(n)) p.words = w.value();
    if (const auto u = G.get_attrib_by_name<object_uid_att>(n)) p.object_uid = u.value();
    if (const auto v = G.get_attrib_by_name<pref_value_att>(n)) p.value = v.value();
    if (const auto r = G.get_attrib_by_name<pref_radius_att>(n)) p.radius = r.value();
    if (const auto t = G.get_attrib_by_name<pref_said_ms_att>(n)) p.said_ms = static_cast<std::int64_t>(t.value());
    // The graph is shared and persistent: a node no decode_claim checked (an old or buggy writer) must not reach the costs
    // with a zero / negative / non-finite value or radius (NaN clearance density, a 0 m/s ceiling). Same rule as decode_claim.
    if (not motion_values_valid(p)) return std::nullopt;
    return p;
}

/// Every active place preference on the graph.
inline std::vector<PlacePreference> load_place_preferences(DSR::DSRGraph& G)
{
    std::vector<PlacePreference> out;
    for (const auto& n : G.get_nodes_by_type("metaconcept"))
        if (n.name().starts_with(kNodePrefix))
            if (auto p = read_preference_node(G, n)) out.push_back(std::move(*p));
    return out;
}

/// A live room node's key (its `room_id`), the identity preferences name rooms by ("room_<key>"); nullopt when the
/// node is gone or carries no room_id.
inline std::optional<std::uint64_t> live_room_key(DSR::DSRGraph& G, std::uint64_t room_node)
{
    const auto n = G.get_node(room_node);
    if (not n) return std::nullopt;
    const auto k = G.get_attrib_by_name<room_id_att>(*n);
    if (not k) return std::nullopt;
    return static_cast<std::uint64_t>(k.value());
}
}   // namespace rc::pref
