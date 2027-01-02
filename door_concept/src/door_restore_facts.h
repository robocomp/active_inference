#pragma once
// door_restore_facts.h — DR3 F2: what a restore knows of every live door node, read from the graph. Split out of
// SpecificWorker::restore_rows so the two flags hole_holders turns on (of_room, entry_face) are tested on a real DSR graph
// (tests/test_door_restore_facts.cpp): a wrong flag here would pass every pure test.
//
//   of_room     the node's parent chain reaches the room being restored (descends_from over parent_att: door -> wall -> room)
//   entry_face  the node is the face the room was ENTERED through (exit_fact::entered_through, link 2)
//   room        the room the node's RT chain hangs from (exit_fact::room_of), for the log
//   xy_in_room  its aperture in the restored room's frame: `own_place(id)` for a door of the room this agent fits (its belief),
//               else `chain_place(name)` (the RT chain, two localisations for a face of another room)
//
// Graph API only (thread-safe); the callables keep the fitter and the transform cache out of this header.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <dsr/api/dsr_api.h>

#include "door_identity_table.h"
#include "../../common/room_transition/exit_fact.h"

namespace rc::door
{
/// own_place(id) -> std::optional<std::optional<Eigen::Vector2f>>: outer nullopt = not one of this agent's fitted doors.
/// chain_place(name) -> std::optional<Eigen::Vector2f>.
template <class OwnPlace, class ChainPlace>
[[nodiscard]] std::vector<LiveDoorFact> live_door_facts(DSR::DSRGraph& G, std::uint64_t new_room, OwnPlace&& own_place,
                                                        ChainPlace&& chain_place)
{
    const auto entered = rc::exit_fact::entered_through(G, new_room);
    const auto parent_of = [&](std::uint64_t x) -> std::uint64_t
    {
        const auto xn = G.get_node(x);
        return xn.has_value() ? G.get_attrib_by_name<parent_att>(xn.value()).value_or(0) : 0;
    };
    std::vector<LiveDoorFact> facts;
    for (const auto& n : G.get_nodes_info_by_type("object"))
    {
        if (not n.name().starts_with("door_")) continue;
        LiveDoorFact l{.name = n.name(), .of_room = descends_from(n.id(), new_room, parent_of),
                       .entry_face = entered.has_value() and *entered == n.id(), .xy_in_room = std::nullopt, .room = {}, .id = n.id()};
        if (const auto r = rc::exit_fact::room_of(G, n.id()); r != 0)
            if (const auto rn = G.get_node_info(r); rn.has_value()) l.room = rn->name();
        std::optional<std::optional<Eigen::Vector2f>> own;
        if (l.of_room) own = own_place(n.id());
        l.xy_in_room = own.has_value() ? *own : chain_place(n.name());
        facts.push_back(std::move(l));
    }
    return facts;
}
}  // namespace rc::door
