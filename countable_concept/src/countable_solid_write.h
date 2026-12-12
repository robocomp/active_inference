// countable_solid_write.h — NI1 v3, ruling R15 (owner 12-12): the published SOLID of a countable object is written ATOMICALLY.
//
// What a neighbour reads of this object (CountableFitter::refresh_neighbours: the room→object RT translation + yaw, and width_m /
// depth_m / height_m) is ONE solid: the centre and the extents of the same published state θ_pub. Before R15 the two had different
// gates — the extents and the mesh on a 3 mm / 5 mrad change, the RT pose on a 5 cm corner-motion band — so a projected share below
// 5 cm (NI1's typical 1–3 cm) never reached the RT while the extents did: neighbours read a stale centre with fresh extents, a solid
// that was never any state of this object, and the agents' block-coordinate solve (countable_interpenetration.h) ran on poses that
// were not its iterates (reviews A-C2, B-I2, C-I1/I2; live: a 1–1.3 cm chair share never written, ~1.5 cm overlap left on the graph).
//
// Now one gate decides for the whole solid: the RT translation, the yaw, w/h/H (height_m) and the mesh are written together, from
// the same state, whenever ANY of them moved more than the existing publish resolution (3 mm / 5 mrad, kPosEps / kYawEps — the
// gate that already froze the mesh against viewer jitter; no new constant). The 5 cm RT band is retired for countable objects only;
// hood/table/cabinet agents keep theirs (rc::rtcov::rt_pose_moved, untouched). Pure and DSR-free so the tests run the agent's gate.
#pragma once

#include <cmath>
#include <limits>
#include <numbers>

#include "countable_model.h"   // CountableState

namespace rc
{

// The last solid written to the graph (every field from one published state).
struct WrittenSolid
{
    float cx = std::numeric_limits<float>::max();
    float cy = std::numeric_limits<float>::max();
    float w = std::numeric_limits<float>::max();
    float h = std::numeric_limits<float>::max();
    float H = std::numeric_limits<float>::max();
    float yaw = std::numeric_limits<float>::max();
    float base = std::numeric_limits<float>::max();   // OF1: a resting body's base b̄ (its RT z and height_m = H − b̄ move with it)
};

inline constexpr float kSolidPosEps = 0.003f;   // 3 mm: the publish resolution of a position or an extent
inline constexpr float kSolidYawEps = 0.005f;   // ~0.3°: the publish resolution of the yaw

// Whether the solid must be (re)written: any of its parameters moved beyond the publish resolution since the last write. `base` is
// read only for a resting body (rests_on): floor-anchored and hanging bodies carry their base in H.
inline bool solid_changed(const CountableState& s, float base, bool rests_on, const WrittenSolid& last)
{
    return std::abs(s.cx - last.cx) > kSolidPosEps or
           std::abs(s.cy - last.cy) > kSolidPosEps or
           std::abs(s.w - last.w) > kSolidPosEps or
           std::abs(s.h - last.h) > kSolidPosEps or
           std::abs(s.countable_height - last.H) > kSolidPosEps or
           std::abs(static_cast<float>(std::remainder(s.yaw - last.yaw, 2.0 * std::numbers::pi))) > kSolidYawEps or
           (rests_on and std::abs(base - last.base) > kSolidPosEps);
}

inline WrittenSolid written_solid_of(const CountableState& s, float base)
{
    return {s.cx, s.cy, s.w, s.h, s.countable_height, s.yaw, base};
}

}  // namespace rc
