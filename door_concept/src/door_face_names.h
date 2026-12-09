#pragma once
// door_face_names.h — DN1: which name a door FACE asks for when door_concept makes it from something it already knows (a crossing's
// entry mirror, the door recreated in the room entered). PURE (no DSR): the worker reads the graph and ltsm's topology, this decides,
// tests/test_door_face_names.cpp checks it across a cold run and a warm one.
//
// Before DN1 (6e8ecef0) the mirror asked for its SOURCE's name. The source is live in the room being left, so the request always lost
// and the mirror took a fresh counter name, while ltsm archived that mirror by place onto the face it already knew: memory kept the old
// name and every tour minted new ones (tour1: door_22..25, then door_26..29 for the same doors).
//
// Now the face asks for the name MEMORY holds for it: the other face of ltsm's passage through the crossed face. When a live node still
// wears that name (memory may name both faces of a passage alike, r1_door_21 <-> r3_door_21), the face takes a fresh name now and the
// remembered one once that node is gone (rename on archive, owner note 10-30). A face memory has never seen asks for its source's name,
// as before. No thresholds: identity is ltsm's (by place, written into the passage); this only reads it.
#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include "../../common/ltsm_topology/topology_decode.h"

namespace rc::door::facename
{
struct NamePlan
{
    std::string preferred;                 ///< the name asked of allocate_door_name (empty or taken ⇒ a fresh counter name)
    std::optional<std::string> rename_to;  ///< the remembered name to take once no live node holds it (rename on archive)
};

/// The name memory holds for the face, in `room`, of the passage crossed through `source_face` (a live name) of `from_room`. The passage is
/// found by the crossed face's name, else by its `live_door` (ltsm sets it BY PLACE for a face remade under another name). nullopt when
/// memory has no such passage: a hole never crossed between these rooms.
[[nodiscard]] inline std::optional<std::string> remembered_far_face(const rc::topo::Topology* topo, std::string_view room,
                                                                    std::string_view from_room, std::string_view source_face)
{
    if (topo == nullptr or room.empty() or from_room.empty() or room == from_room) return std::nullopt;
    for (const bool by_live_door : {false, true})
        for (const auto& p : topo->passages)
        {
            const auto source_is = [&](const std::string& face) {
                return by_live_door ? (p.live_door.has_value() and *p.live_door == source_face) : rc::topo::face_live_name(face) == source_face;
            };
            if (p.room_a == from_room and p.room_b == room and source_is(p.face_a) and not p.face_b.empty())
                return rc::topo::face_live_name(p.face_b);
            if (p.room_b == from_room and p.room_a == room and source_is(p.face_b) and not p.face_a.empty())
                return rc::topo::face_live_name(p.face_a);
        }
    return std::nullopt;
}

/// The name an entry mirror (or the door recreated after a crossing) asks for: the face `source_face` of `from_room` carried into `room`.
///  * memory names this face and no live node wears that name   -> ask for it;
///  * memory names it but a live node wears it                 -> ask for the source's name now (live ⇒ fresh), rename when free;
///  * memory has never seen this face                          -> ask for the source's name (as before DN1).
[[nodiscard]] inline NamePlan mirror_name_plan(const rc::topo::Topology* topo, std::string_view room, std::string_view from_room,
                                               std::string_view source_face, std::span<const std::string> live_door_names)
{
    const auto rem = remembered_far_face(topo, room, from_room, source_face);
    if (not rem.has_value())
        return {std::string(source_face), std::nullopt};
    if (std::ranges::find(live_door_names, *rem) == live_door_names.end())
        return {*rem, std::nullopt};
    return {std::string(source_face), *rem};
}
}  // namespace rc::door::facename
