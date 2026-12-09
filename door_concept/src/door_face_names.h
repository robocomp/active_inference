#pragma once
// door_face_names.h — DN1: which name a door FACE asks for when door_concept makes it from something it already knows (a crossing's
// entry mirror). PURE (no DSR): the worker reads the graph and ltsm's topology, this decides, tests/test_door_face_names.cpp checks it
// across two runs.
//
// The rule as it stands at 6e8ecef0: the mirror asks for its SOURCE's name. The source is live in the room being left, so the request
// always loses and the mirror takes a fresh counter name (allocate_door_name). Memory then archives that mirror onto the face it
// already knows by place, so memory keeps the old name while every tour mints new ones.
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

/// The name an entry mirror asks for: the face `source_face` of `from_room` carried into `room`.
[[nodiscard]] inline NamePlan mirror_name_plan(const rc::topo::Topology* /*topo*/, std::string_view /*room*/, std::string_view /*from_room*/,
                                               std::string_view source_face, std::span<const std::string> /*live_door_names*/)
{
    return {std::string(source_face), std::nullopt};
}
}  // namespace rc::door::facename
