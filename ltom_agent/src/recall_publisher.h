// Recall nodes: ltom's offer of "this remembered object is probably still around here" to the concept agents.
// A recall node is a `metaconcept` named `ltom_recall_<uid decimal>`, an RT child of the live room at the remembered
// pose, with `object_uid` and `object_subtype` only. Main thread only (graph writes + the RT API).
#pragma once
#include "recall_select.h"
#include "../../common/recall_match/recall_resolved.h"

#include <dsr/api/dsr_api.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>

#include "../../common/owned_nodes/owned_nodes.h"
#include "../../common/rt_covariance/rt_covariance.h"

namespace ltom
{
// The nodes this agent owns besides its agent node: the stale sweep (agent + test) and nothing else defines them.
inline const rc::owned::Spec kRecallSpec{.agent = "ltom_agent", .name_prefix = "ltom_recall_", .node_types = {"metaconcept"},
                                                  .legacy_parent_types = {}, .affordance_prefix = {}};

// RO1: the statement node (rc::kRecallResolvedName); the prefix is the whole name.
inline const rc::owned::Spec kStatementSpec{.agent = "ltom_agent", .name_prefix = std::string(rc::kRecallResolvedName), .node_types = {"metaconcept"},
                                            .legacy_parent_types = {}, .affordance_prefix = {}};

// The room recalls may be offered under: `room` unless it is a proto-room (provisional frame; graph_sightings records
// nothing there either, and a trailing-digit key could coincide with a remembered room's).
inline std::optional<std::uint64_t> recall_room(DSR::DSRGraph& G, std::optional<std::uint64_t> room)
{
    if (room and G.get_edge(*room, *room, "proto").has_value()) return std::nullopt;   // == rc::room::is_proto
    return room;
}

// A keyframe's pose variances as an RT covariance (z and roll/pitch are the floor prior).
rc::rtcov::Se3Var keyframe_variances(const Keyframe& k);

class RecallPublisher
{
public:
    explicit RecallPublisher(std::shared_ptr<DSR::DSRGraph> G);
    // Make the graph hold exactly `want` under room `room_id`: insert missing, move changed, delete the rest.
    // room_id == nullopt means "no room known": nothing is held. Only touches metaconcept nodes named ltom_recall_* and the one
    // statement node (rc::kRecallResolvedName, RO1): inserted under `room_id` AFTER its offers, deleted when the room is left.
    void sync(std::optional<std::uint64_t> room_id, std::span<const Recall> want) { sync(room_id, want, room_id); }
    // `statement_room`: the room whose offers are stated resolved. It differs from room_id where no offer can be made (a proto room):
    // ltom still states it (empty), so a concept agent waiting on it is not left waiting.
    void sync(std::optional<std::uint64_t> room_id, std::span<const Recall> want, std::optional<std::uint64_t> statement_room);

private:
    void sync_link(const DSR::Node& node, const Recall& r);
    void sync_exist(const DSR::Node& node, const Recall& r);
    std::shared_ptr<DSR::DSRGraph> G_;
    std::unique_ptr<DSR::RT_API> rt_api_;
    std::set<std::string> warned_;   // failures are logged once per (node, what)

    void warn_once(const std::string& name, const char* what);
    bool insert(std::uint64_t room_id, const Recall& r);
    void sync_statement(std::optional<std::uint64_t> room_id, bool publish);
    void write_pose(std::uint64_t room_id, std::uint64_t node_id, const std::string& name, const Recall& r);
    bool pose_current(const Recall& r) const;
    std::map<std::uint64_t, Keyframe> written_;   // uid -> keyframe last written to its node
};
}
