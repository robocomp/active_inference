// claim_memory.h — the cycle's foreign claims, with the producer's belief and a memory for unresolved poses (owner 2026-12-14, tourDY door_25).
// Header-only, DSR-free; DoorCore::step builds claims_ through one of these from the cycle's recorded object snapshot.
//
// ★A POSE THAT DID NOT RESOLVE IS NOT AN OBJECT THAT LEFT. The snapshot records every foreign object/box node; its claim needs the node's
//  true extents (width_m, depth_m) and its room-frame transform. A cycle on which either fails to read (the transform's chain mid-rewrite, an
//  attribute between two writes) used to drop the claim for that cycle only, and every consumer — the existence cover above all — saw the
//  object vanish and reappear (the suspected cause of tourDY door_25's L alternating between about +2.2 and −0.3 on consecutive cycles;
//  the log could not tell which claim was missing — door_existence_log.csv now carries n_claims / n_claims_held). The node being in the snapshot
//  is the evidence that the object is still there; a missing reading of its pose is no evidence at all, so the last pose read stands.
//  What does remove it: the node gone from the snapshot (deleted), or a different room frame (the remembered pose is in the old one).
//  No timeout, no count: the memory lasts exactly as long as the evidence for the object does.
//
// The claim carries the producer's P(exists) and position covariance when the snapshot recorded them (ObjectInfo v6), else the hard
// footprint (p = 1, cov = 0: OX1's no-belief rule).
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "door_cycle_io.h"
#include "../../../common/exclusion/claims.h"
#include "../../../common/nbv/identified_obstacle.h"

namespace rc::door::core
{
class ClaimMemory
{
public:
    /// This cycle's claims (foreign: names not starting with "door"), in snapshot order. `room` names the frame the poses are in.
    std::vector<rc::exclusion::Claim> update(const std::vector<ObjectInfo>& objects, std::string_view room)
    {
        if (room != room_) { last_.clear(); room_ = std::string(room); }
        held_ = 0;
        std::vector<rc::nbv::IdentifiedObstacle> obs;
        std::vector<const ObjectInfo*> src;
        std::vector<std::uint64_t> unresolved;
        std::unordered_map<std::uint64_t, rc::exclusion::Claim> next;
        for (const auto& o : objects)
        {
            if (o.is_anchor) continue;   // a robot-relative copy of an object hung from the robot: the original is in the list
            if (rc::nbv::has_footprint(o.width_m, o.depth_m) and o.room_T_node.has_value())
            {
                obs.push_back(rc::nbv::identified_obstacle(o.name, o.id, o.width_m.value(), o.depth_m.value(), o.height_m, o.room_T_node.value()));
                auto& fp = obs.back().fp;
                if (o.exist_prob.has_value()) fp.p_exists = *o.exist_prob;
                if (o.pos_cov.has_value()) { fp.cov_xx = (*o.pos_cov)[0]; fp.cov_xy = (*o.pos_cov)[1]; fp.cov_yy = (*o.pos_cov)[2]; }
            }
            else
                unresolved.push_back(o.id);
        }
        std::vector<rc::exclusion::Claim> out = rc::exclusion::foreign_claims_from(obs, "door");
        for (const auto& c : out) next.emplace(c.id, c);
        for (const auto id : unresolved)
            if (const auto it = last_.find(id); it != last_.end() and not next.contains(id))
            {
                out.push_back(it->second);
                next.emplace(id, it->second);
                ++held_;
            }
        last_ = std::move(next);
        return out;
    }
    /// How many of the last update's claims are remembered poses (their node present, its pose unread this cycle).
    [[nodiscard]] int held() const { return held_; }

private:
    std::string room_;
    std::unordered_map<std::uint64_t, rc::exclusion::Claim> last_;
    int held_ = 0;
};
}  // namespace rc::door::core
