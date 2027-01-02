#include "recall_publisher.h"

#include "../../common/rt_write/rt_write.h"   // rc::rt::discard — the shared, commented discard of a timed RT write's result

#include <cmath>
#include <map>
#include <print>
#include <string>
#include <vector>

namespace ltom
{
namespace
{
constexpr std::string_view kPrefix = "ltom_recall_";
// Not read by any consumer of a recall node (they use x, y, yaw): z is the floor, roll/pitch the shared floor prior.
constexpr float kVarZ = 1e-4f;

// The owner's P(exists) with the person's open reports folded in on the log-odds scale (reported evidence, spec 2026-12-08).
// p of exactly 0 or 1 stays there (infinite log-odds absorb any finite report).
float folded_exist(float p, double report_logit)
{
    if (report_logit == 0.0) return p;
    const double l = std::log(static_cast<double>(p) / (1.0 - static_cast<double>(p))) + report_logit;
    return static_cast<float>(1.0 / (1.0 + std::exp(-l)));
}

std::string name_of(std::uint64_t uid) { return std::string(kPrefix) + std::to_string(uid); }
}   // namespace

rc::rtcov::Se3Var keyframe_variances(const Keyframe& k)
{
    return {static_cast<float>(k.pose.vx), static_cast<float>(k.pose.vy), kVarZ,
            rc::rtcov::kFlatRollPitchVar, rc::rtcov::kFlatRollPitchVar, static_cast<float>(k.pose.vyaw)};
}

RecallPublisher::RecallPublisher(std::shared_ptr<DSR::DSRGraph> G) : G_(std::move(G)), rt_api_(G_->get_rt_api()) {}

void RecallPublisher::warn_once(const std::string& name, const char* what)
{
    if (warned_.insert(name + "|" + what).second)
        std::println(stderr, "[ltom] recall {}: {}", name, what);
}

// What this class last wrote for the node. The RT edge holds a history ring, so reading the pose back means picking the
// head block; comparing against our own record is exact and simpler (this class is the only writer of these edges).
bool RecallPublisher::pose_current(const Recall& r) const
{
    const auto it = written_.find(r.uid);
    if (it == written_.end()) return false;
    const auto& a = it->second.pose;
    const auto& b = r.kf.pose;
    return a.x == b.x and a.y == b.y and a.yaw == b.yaw and a.vx == b.vx and a.vy == b.vy and a.vyaw == b.vyaw;
}

void RecallPublisher::write_pose(std::uint64_t room_id, std::uint64_t node_id, const std::string& name, const Recall& r)
{
    const auto& p = r.kf.pose;
    auto room = G_->get_node(room_id);
    if (not room) { warn_once(name, "room node vanished"); return; }
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(*room, node_id,
                                      {static_cast<float>(p.x), static_cast<float>(p.y), 0.0f},
                                      {0.0f, 0.0f, static_cast<float>(p.yaw)}));   // untimestamped, sole writer: TooOld impossible
    float last_trace = 0.0f;
    // Record the pose as written only when the edge exists AND its covariance landed: otherwise the next sync retries.
    if (not G_->get_edge(room_id, node_id, "RT")) { warn_once(name, "RT edge write failed"); return; }
    if (not rc::rtcov::publish(*G_, room_id, node_id, keyframe_variances(r.kf), last_trace, true, name))
    {
        warn_once(name, "rt_covariance write failed");
        return;
    }
    written_[r.uid] = r.kf;
}

// The link can appear, change or go while the recall stays offered: written only on change.
void RecallPublisher::sync_link(const DSR::Node& node, const Recall& r)
{
    auto n = node;
    const auto uid = G_->get_attrib_by_name<same_as_uid_att>(n).value_or(0);
    const auto prob = G_->get_attrib_by_name<same_as_prob_att>(n).value_or(0.f);
    if (uid == r.same_as_uid and prob == r.same_as_prob) return;
    if (r.same_as_uid == 0)
    {
        G_->remove_attrib_local<same_as_uid_att>(n);
        G_->remove_attrib_local<same_as_prob_att>(n);
    }
    else
    {
        G_->add_or_modify_attrib_local<same_as_uid_att>(n, r.same_as_uid);
        G_->add_or_modify_attrib_local<same_as_prob_att>(n, r.same_as_prob);
    }
    G_->update_node(n);
}

// The reports can appear, change or be scored while the recall stays offered: written only on change.
void RecallPublisher::sync_exist(const DSR::Node& node, const Recall& r)
{
    if (not r.exist_prob.has_value()) return;
    auto n = node;
    const float want = folded_exist(*r.exist_prob, r.report_logit);
    if (G_->get_attrib_by_name<obj_exist_prob_att>(n) == std::optional<float>{want}) return;
    G_->add_or_modify_attrib_local<obj_exist_prob_att>(n, want);
    G_->update_node(n);
}

bool RecallPublisher::insert(std::uint64_t room_id, const Recall& r)
{
    const std::string name = name_of(r.uid);
    const auto room = G_->get_node(room_id);
    if (not room) { warn_once(name, "room node vanished"); return false; }
    auto n = DSR::Node::create<metaconcept_node_type>(name);
    G_->add_or_modify_attrib_local<object_uid_att>(n, r.uid);
    G_->add_or_modify_attrib_local<object_subtype_att>(n, r.cls);
    G_->add_or_modify_attrib_local<parent_att>(n, room_id);
    G_->add_or_modify_attrib_local<level_att>(n, G_->get_attrib_by_name<level_att>(*room).value_or(1) + 1);
    // The owner's P(exists) pooled over the memory's sightings (RO3, Repertory::observe): the resurrecting agent takes it as
    // this candidate's prior (recall_match.h).
    if (r.exist_prob.has_value()) G_->add_or_modify_attrib_local<obj_exist_prob_att>(n, folded_exist(*r.exist_prob, r.report_logit));
    // The remembered colour (changed object, 2026-11-15): the concept agent's identity link weighs it.
    if (not r.color_name.empty())
    {
        G_->add_or_modify_attrib_local<color_name_att>(n, r.color_name);
        G_->add_or_modify_attrib_local<color_prob_att>(n, r.color_prob);
    }
    if (r.same_as_uid != 0)   // a memory continuing as a live object: that object keeps the link, no birth takes it
    {
        G_->add_or_modify_attrib_local<same_as_uid_att>(n, r.same_as_uid);
        G_->add_or_modify_attrib_local<same_as_prob_att>(n, r.same_as_prob);
    }
    const auto id = G_->insert_node(n);
    if (not id) { warn_once(name, "insert_node failed"); return false; }
    write_pose(room_id, *id, name, r);
    std::println("[ltom] recall offered {} ({}) in room {}", name, r.cls, room->name());
    return true;
}

// The statement "my offers for this room are on the graph" (recall_resolved.h): one node under the room, present exactly while that
// holds. publish=false only retracts a stale one; publish=true (after the offers were written) also inserts it, so a reader that
// sees it sees every offer too.
void RecallPublisher::sync_statement(std::optional<std::uint64_t> room_id, bool publish)
{
    const std::string name(rc::kRecallResolvedName);
    bool kept = false;
    std::vector<std::uint64_t> stale;
    for (const auto& n : G_->get_nodes_info_by_type("metaconcept"))
    {
        if (n.name() != name) continue;
        if (room_id and G_->get_edge(*room_id, n.id(), "RT")) kept = true;
        else stale.push_back(n.id());
    }
    for (const auto id : stale)
        if (not G_->delete_node(id)) warn_once(name, "delete_node failed");
    if (not publish or not room_id or kept) return;
    auto room = G_->get_node(*room_id);
    if (not room) { warn_once(name, "room node vanished"); return; }
    auto n = DSR::Node::create<metaconcept_node_type>(name);
    G_->add_or_modify_attrib_local<parent_att>(n, *room_id);
    G_->add_or_modify_attrib_local<level_att>(n, G_->get_attrib_by_name<level_att>(*room).value_or(1) + 1);
    const auto id = G_->insert_node(n);
    if (not id) { warn_once(name, "insert_node failed"); return; }
    rc::rt::discard(rt_api_->insert_or_assign_edge_RT(*room, *id, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}));   // fresh edge, no timestamp: TooOld impossible
    if (not G_->get_edge(*room_id, *id, "RT")) { warn_once(name, "RT edge write failed"); return; }
    std::println("[ltom] offers resolved for room {}", room->name());
}

void RecallPublisher::sync(std::optional<std::uint64_t> room_id, std::span<const Recall> want, std::optional<std::uint64_t> statement_room)
{
    sync_statement(statement_room, false);   // a statement about a room we have left (or about none) goes first; the new one only after the offers
    std::map<std::string, const Recall*> wanted;
    if (room_id)
        for (const auto& r : want) wanted.emplace(name_of(r.uid), &r);

    std::set<std::string> kept;
    std::vector<std::pair<std::uint64_t, std::string>> to_delete;
    for (const auto& n : G_->get_nodes_by_type("metaconcept"))
    {
        if (not n.name().starts_with(kPrefix)) continue;
        const auto it = wanted.find(n.name());
        // Not wanted, or hanging under another room (we re-create it under this one): delete.
        if (it == wanted.end() or not G_->get_edge(*room_id, n.id(), "RT")) { to_delete.emplace_back(n.id(), n.name()); continue; }
        kept.insert(n.name());
        sync_link(n, *it->second);
        sync_exist(n, *it->second);
        if (not pose_current(*it->second))
            write_pose(*room_id, n.id(), n.name(), *it->second);   // move: same node, new RT pose
    }
    for (const auto& [id, name] : to_delete)
        if (G_->delete_node(id)) { std::println("[ltom] recall withdrawn {}", name); }
        else warn_once(name, "delete_node failed");
    for (auto it = written_.begin(); it != written_.end();)   // forget what is no longer on the graph
        it = wanted.contains(name_of(it->first)) and kept.contains(name_of(it->first)) ? std::next(it) : written_.erase(it);

    bool complete = true;   // an offer that failed to insert is no reason to vouch for the set
    for (const auto& [name, r] : wanted)
        if (not kept.contains(name) and not insert(*room_id, *r)) complete = false;
    sync_statement(statement_room, complete);   // last: every offer for this room is on the graph
}
}   // namespace ltom
