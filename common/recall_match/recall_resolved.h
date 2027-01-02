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
#include <optional>
#include <string>
#include <string_view>

namespace rc
{
inline constexpr std::string_view kRecallResolvedName = "ltom_offers_resolved";   // NOT "ltom_recall_*": that prefix is the offers'

/// ltom is live when its agent node is on the graph and not Degraded or Waiting (the presence state every agent publishes; the same
/// reading as ltom's own graph_sightings: an owner that is gone OR Degraded is absent). A node with no state yet counts as live.
inline bool ltom_alive(DSR::DSRGraph& G)
{
    const auto live = [](const auto& st) { return not st.has_value() or (st.value() != "Degraded" and st.value() != "Waiting"); };
    // The ltom seen last is asked first, by name: every agent asks this each cycle, and the scan copies every agent node. A live one
    // settles it ("is there ANY live ltom"); anything else falls through to the scan.
    static thread_local std::string last_seen;
    if (not last_seen.empty())
        if (const auto id = G.get_id_from_name(last_seen); id.has_value() and live(G.get_attrib_by_name<agent_presence_state_att>(*id))
                                                           and G.get_name_from_id(*id) == last_seen)   // still there after the read
            return true;
    for (const auto& n : G.get_nodes_by_type("agent"))
    {
        if (not n.name().starts_with("ltom_agent")) continue;
        if (live(G.get_attrib_by_name<agent_presence_state_att>(n))) { last_seen = n.name(); return true; }
    }
    return false;
}

/// True when ltom has stated its offers for `room_id`, or there is no live ltom to state them (a statement left behind by a dead ltom
/// vouches for nothing).
inline bool recall_state_known(DSR::DSRGraph& G, std::uint64_t room_id)
{
    if (not ltom_alive(G)) return true;
    if (room_id == 0) return false;
    const auto marker = G.get_id_from_name(std::string(kRecallResolvedName));
    return marker.has_value() and G.get_edge(room_id, *marker, "RT").has_value();
}

/// May a birth in the agent's `latched` room go ahead now? A birth waits ONLY where its offers will be read, i.e. latched == current
/// (rc::recall_room); anywhere else no candidate is read and there is nothing to be told. Where it does wait, the wait ends on an
/// event: ltom states every room it can be in (protos and rooms with no memory key included, as an empty statement) within its poll,
/// and a dead, Degraded or Waiting ltom is no one to wait for. So no held birth outlives a live ltom's next poll.
inline bool births_may_proceed(DSR::DSRGraph& G, std::uint64_t latched, std::optional<std::uint64_t> current)
{
    if (latched == 0 or not current.has_value() or *current != latched) return true;
    return recall_state_known(G, latched);
}
}   // namespace rc
