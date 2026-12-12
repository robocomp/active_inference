/*
 * common/exclusion/data_solid.h — NI1 v3 R16 (owner 12-12): a neighbour's DATA-ONLY solid, as the exclusion claims read it.
 * PURE (no DSR): the graph reader is rc::exclusion::foreign_claims (exclusion.h); the tests and countable_concept share it.
 *
 * WHY HERE (final review v3.1 I3). An agent with the non-interpenetration term (countable_concept) publishes two solids: its RT +
 * width_m/depth_m/height_m are the NI PROJECTION of its data-only belief (what planners, NBV, the controller and the viewer read),
 * and the node attribute `data_solid` is the data-only belief itself. The exclusion claims weigh a NEIGHBOUR's recursion
 * (explained_by_other in its fit, p_unclaimed in its birth and existence): fed the projected solid, NI leaks back into every other
 * agent's data-only belief. countable_concept swapped the claim after the fact, so cabinet, bottle and door kept reading the
 * projection. The swap now lives in the one claims reader everyone calls; planners and NBV (collect_graph_obstacles) stay on the RT.
 *
 * Layout: { x, y, z, yaw, width_m, depth_m, height_m } in the frame of the node's RT PARENT (the room it hangs from), with the RT's
 * conventions: x, y the footprint centre, z the body's origin (its base), yaw about +z, height_m the extent above z.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <span>

#include <Eigen/Dense>

#include "claims.h"   // rc::exclusion::Claim

namespace rc::exclusion
{

struct DataSolid
{
    float x = 0.0f, y = 0.0f, z = 0.0f, yaw = 0.0f, w = 0.0f, d = 0.0f, height = 0.0f;
};
inline constexpr std::size_t kDataSolidLen = 7;

// The attribute read back: nullopt when malformed (wrong length, a non-finite field, a non-positive extent) — the reader then keeps
// the published solid, which is what an agent that does not publish the attribute (a legacy agent, NI off) leaves on the graph.
inline std::optional<DataSolid> parse_data_solid(std::span<const float> v)
{
    if (v.size() != kDataSolidLen) return std::nullopt;
    for (const float f : v)
        if (not std::isfinite(f)) return std::nullopt;
    const DataSolid s{v[0], v[1], v[2], v[3], v[4], v[5], v[6]};
    if (not (s.w > 0.0f and s.d > 0.0f and s.height > 0.0f)) return std::nullopt;
    return s;
}

// A data solid carried from its parent's frame into another (final review M1): T = the reader's frame ← the parent's frame, a rigid
// transform about +z (rooms are level). The centre and base move with T, the yaw turns by T's, the extents are unchanged.
inline DataSolid transformed(const DataSolid& s, const Eigen::Matrix4d& T)
{
    const Eigen::Vector4d p = T * Eigen::Vector4d(s.x, s.y, s.z, 1.0);
    DataSolid o = s;
    o.x = float(p(0));
    o.y = float(p(1));
    o.z = float(p(2));
    o.yaw = float(std::remainder(double(s.yaw) + std::atan2(T(1, 0), T(0, 0)), 2.0 * std::numbers::pi));
    return o;
}

// A claim as the recursion reads it: the data-only footprint and band [z, z + height_m], in the claim's (the reader's room) frame.
// No data solid ⇒ unchanged.
inline Claim recursion_claim(Claim c, const std::optional<DataSolid>& ds)
{
    if (not ds) return c;
    c.fp.cx = ds->x; c.fp.cy = ds->y; c.fp.w = ds->w; c.fp.h = ds->d; c.fp.yaw = ds->yaw;
    c.z0 = ds->z;
    c.z1 = ds->z + ds->height;
    return c;
}

}  // namespace rc::exclusion
