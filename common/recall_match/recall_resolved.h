// recall_resolved.h — has ltom STATED what it offers for this room? (RO1)
//
// "No recall offers under the room" is two different facts: ltom has looked at the room and remembers nothing there, or ltom has
// not looked at it yet (the robot just came in; the offers follow within ltom's poll). A birth that reads the offers in its birth
// cycle cannot tell them apart, so an object born in the gap takes a fresh uid and the repertory gets a duplicate (store1_p2:
// bed_37 born at 180.151, the room's offers at 180.249). ltom therefore publishes its statement: a `metaconcept` node named
// kResolvedName, an RT child of the room, inserted AFTER that room's recall nodes and deleted when the room is left. Its existence
// under room R reads "every offer for R that I will make now is on the graph (possibly none)". No attribute is added.
// A concept agent that finds no ltom on the graph has no memory to consult: that is a statement too (nothing to wait for).
// Main thread only. Header-only; agents do not include ltom headers, so the name lives here.
#pragma once

#include <dsr/api/dsr_api.h>

#include <cstdint>
#include <string_view>

namespace rc
{
inline constexpr std::string_view kRecallResolvedName = "ltom_offers_resolved";   // NOT "ltom_recall_*": that prefix is the offers'

inline bool ltom_on_graph(DSR::DSRGraph& G)
{
    for (const auto& n : G.get_nodes_by_type("agent"))
        if (n.name().starts_with("ltom_agent")) return true;
    return false;
}

/// True when ltom has stated its offers for `room_id`, or there is no ltom to state them.
inline bool recall_state_known(DSR::DSRGraph& G, std::uint64_t room_id)
{
    if (not ltom_on_graph(G)) return true;
    if (room_id == 0) return false;
    const auto marker = G.get_node(std::string(kRecallResolvedName));
    return marker.has_value() and G.get_edge(room_id, marker->id(), "RT").has_value();
}
}   // namespace rc
