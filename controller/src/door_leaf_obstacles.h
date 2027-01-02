// door_leaf_obstacles.h — convert a DoorLeaf's mutually exclusive hypotheses into rc::ObjectObstacles for GridPlanner /
// standpoint::Oracle, keeping door_leaf.h free of robot_footprint.cpp linkage.
//
//   · 1 positive hypothesis (p = 1.0): one ObjectObstacle with risk_nats = +inf (hard in occ, bit-identical to a hard
//     polygon — clean18 stays an obstacle as good as before).
//   · >= 2 positive hypotheses (Σ p_k = 1): one ObjectObstacle per positive hypothesis sharing `exclusive_group`, each
//     with finite risk_nats = −log(Σ_{j ≠ k} p_j / Σ p). Both GridPlanner (A*, fit_nats_*) and CostToGo (body_risk_at)
//     price them as ONE mutually exclusive mixture: touching subset S costs −log(1 − Σ_{k ∈ S} p_k), +inf only when
//     every hypothesis is touched simultaneously. Live body-band LiDAR returns inside a hypothesis harden only its seen cells.
#pragma once

#include <cstdint>
#include <vector>

#include "local_policy/door_leaf.h"
#include "../../common/standpoint/standpoint_oracle.h"

namespace rc::policy
{
inline constexpr std::uint32_t kPassedLeafExclusiveGroup = 1;

[[nodiscard]] inline std::vector<rc::ObjectObstacle> door_leaf_obstacles(
    const DoorLeaf& leaf, float cell_m, std::uint32_t exclusive_group = kPassedLeafExclusiveGroup)
{
    const auto weighted = door_leaf_weighted_polygons(leaf, cell_m);
    std::vector<rc::ObjectObstacle> out;
    out.reserve(weighted.size());
    const std::uint32_t grp = weighted.size() > 1 ? exclusive_group : 0u;
    for (const auto& w : weighted)
        out.push_back(rc::ObjectObstacle{.polygon = w.polygon, .risk_nats = w.risk_nats, .live_hits = {},
                                         .pos_cov = Eigen::Matrix2f::Zero(), .exclusive_group = grp});
    return out;
}
}  // namespace rc::policy
