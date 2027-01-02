/*
 * bottle_scene_graph.h
 *
 * DSR node/RT I/O layer for bottle_concept. Owns everything that reads or writes
 * the distributed graph for the bottle's geometry and pose:
 *   - table lookups (find_table_node / find_table_top) used to anchor the bottle,
 *   - birthing "bottle_N" cylinder nodes from tracker detections (create_instance_from_detection),
 *   - writing the fitted model back (geometry attrs + mesh + room→bottle RT edge
 *     with its Laplace covariance),
 *   - reading the robot's localisation covariance off the room→robot RT edge.
 *
 * Plain class (no Q_OBJECT) constructed by SpecificWorker once G + the DSR APIs
 * are ready. Runtime-varying inputs (masks, the room node id) are passed
 * per-call rather than cached, so the collaborator never holds stale state.
 */

#pragma once

#include "../../common/support_parent/support_parent.h"   // rc::support:: (SHARED)

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>

#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_rt_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>
#include <dsr/api/dsr_inner_gaussian_api.h>   // Part B: chain covariance propagation

#include "bottle_config.h"
#include "bottle_instance.h"
#include "bottle_model.h"        // BottleState
#include "../../common/mask_ingestor/mask_ingestor.h"   // MaskIngestor::MasksPacket
#include <optional>
#include "../../common/recall_match/recall_match.h"   // rc::Resurrect
#include "../../common/instance_identity/instance_identity.h"   // rc::identity::InstanceCounter

namespace rc {

class BottleSceneGraph
{
public:
    BottleSceneGraph(std::shared_ptr<DSR::DSRGraph> graph,
                     DSR::RT_API* rt_api,
                     DSR::InnerEigenAPI* inner_eigen,
                     BottleConfig& cfg,
                     std::function<void()> relayout = {});

    // The "table" node when the bottle's (bx,by) is over its footprint — the RT parent the bottle
    // hangs from (re-parents room→bottle to table→bottle). std::nullopt ⇒ hang from the room.
    std::optional<DSR::Node> find_table_node(float bx, float by) const;
    // Table-top z (room frame) for the same gate. std::nullopt if no table under (bx,by).
    std::optional<float> find_table_top(float bx, float by) const;

    // Which surface does the bottle rest on? MAP over {room, every table_N} by vertical-support
    // log-evidence: the centre must lie inside a table's ORIENTED footprint AND the OBSERVED base
    // (base_z, not the anchored cz) must sit at its top. σ_z is inflated by the table's published
    // top-z variance, so a poorly-known table is a weak anchor. Returns the chosen RT parent + its
    // top z in room frame (NaN ⇒ room/floor, no z anchor) and the winner's log-evidence margin.
    // ★THE RULE IS SHARED (common/support_parent/support_parent.h, extracted from here 2026-08-17). It was
    // the only implementation in the fleet, and the next object that rests on something is a MICROWAVE on a
    // worktop — cloning this file is the inheritance the shared core exists to prevent. What stays here is
    // the one bottle-specific fact: WHICH node names may support a bottle.
    using SupportDecision = rc::support::Decision;
    SupportDecision decide_support_surface(float cx, float cy, float base_z,
                                           std::uint64_t room_node_id) const;
    // Table top z (room frame) of a specific table node id, or NaN if it's not a valid table.
    float table_top_of(std::uint64_t table_id) const;

    // BIRTH (InstanceTracker): create a fresh auto-named "bottle_<N>" node at a detection centroid with
    // the default prior size, parented by the support decision. Returns the new node id (0 on failure).
    // A resurrection (ltom recall): the newborn takes the remembered bottle's number and uid instead of issuing new ones.
    // Last number the persisted counter issued (opens the counter on first use).
    int identity_last();
    using Resurrect = rc::Resurrect;
    std::uint64_t create_instance_from_detection(const Eigen::Vector3f& centroid_room,
                                                 std::uint64_t room_node_id,
                                                 std::optional<Resurrect> r = std::nullopt);

    // Publish the instance's fitted model to its DSR node (geometry attrs + FE + mesh + RFE queue) and
    // RT edge — only when pose/size moved past the dead-band (FE jitter alone never triggers a rewrite).
    void step_write_model(BottleInstance& inst, DSR::Node& node, float free_energy);
    // Write the room-frame fit on the room/table→bottle RT edge (parent-frame transformed) + P_bottle.
    void write_rt_pose(BottleInstance& inst);

    // Part B: enable adding the localization/chain covariance J·Σ_chain·Jᵀ (source frame → fit frame,
    // capture-stamp pinned) to the published RT-edge cov, via InnerGaussianAPI. Off until set.
    void set_chain_cov_source(DSR::InnerGaussianAPI* gaussian, std::string source_frame, bool enabled);

    // The robot's XY localisation covariance off the room→robot RT edge (0.01·I fallback).
    Eigen::Matrix2f read_robot_covariance(std::uint64_t room_node_id) const;

    // Flat triangle list (room frame) for the cylinder: side wall + top/bottom caps.
    static std::vector<float> make_cylinder_mesh(const BottleState& s, int segments = 16);

private:
    std::shared_ptr<DSR::DSRGraph> G_;
    DSR::RT_API*        rt_api_      = nullptr;
    DSR::InnerEigenAPI* inner_eigen_ = nullptr;
    DSR::InnerGaussianAPI* gaussian_ = nullptr;   // Part B: chain covariance (set via set_chain_cov_source)
    std::string         chain_src_frame_;          // measurement frame the chain cov is computed from
    bool                chain_cov_enabled_ = false;
    BottleConfig&        cfg_;
    std::function<void()> relayout_;   // re-run the graph twopi layout after a node is created/removed

    std::optional<rc::identity::InstanceCounter> identity_;   // persisted bottle_<N> numbers (common/instance_identity), opened at the first birth
    std::unordered_set<std::uint64_t> rt_write_too_old_nodes_;   // per-node change-of-state reporting on WriteResult::TooOld
};

}  // namespace rc
