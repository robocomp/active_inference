// countable_solid_write.h — NI1 v3, ruling R15 (owner 12-12): the published SOLID of a countable object is written ATOMICALLY.
//
// What a neighbour reads of this object (CountableFitter::refresh_neighbours: the room→object RT translation + yaw, and width_m /
// depth_m / height_m) is ONE solid: the centre and the extents of the same published state θ_pub. Before R15 the two had different
// gates — the extents and the mesh on a 3 mm / 5 mrad change (pre-R15), the RT pose on a 5 cm corner-motion band — so a projected share below
// 5 cm (NI1's typical 1–3 cm) never reached the RT while the extents did: neighbours read a stale centre with fresh extents, a solid
// that was never any state of this object, and the agents' block-coordinate solve (countable_interpenetration.h) ran on poses that
// were not its iterates (reviews A-C2, B-I2, C-I1/I2; live: a 1–1.3 cm chair share never written, ~1.5 cm overlap left on the graph).
//
// Now one gate decides for the whole solid: the RT translation, the yaw, w/h/H (height_m) and the mesh are written together, from
// the same state, whenever a footprint point or an extent moved more than the gate's RESOLUTION. Its pose part is the CORNER-MOTION
// metric |Δc| + ½·diag·|Δyaw| (review I1; the statement rc::rtcov::rt_pose_moved makes with 5 cm): the farthest footprint point
// moved; the extents and a resting body's base are compared one by one. The resolution is the one of what is published (R17, owner
// 12-12, "exact while adjusting"):
//  · NORMAL MOTION (no projection active): 3 mm (kSolidPosEps), the existing publish resolution — the gate that already froze the
//    mesh against viewer jitter, no new constant.
//  · ADJUSTING (this object's NI projection is active: a pair penetrates at θ̂, so θ_pub ≠ θ̂): the SOLVER's resolution of θ_pub,
//    Projection::resolution_m (countable_interpenetration.h: the LM stop length plus the depth Jacobian's central-difference
//    rounding, in metres) — a change below it is not information the solver has, a change above it is written. The neighbours'
//    projections read this solid AS WRITTEN; a 3 mm step there froze the agents' block-coordinate descent wherever it first moved
//    < 3 mm per round — order- and schedule-dependent, up to 0.5 σ from the joint MAP (review v3-P1 C1: table share 0.77 vs
//    4.39 cm, MAP 2.57). Writes stop by themselves: the agents' map contracts until its steps are below the resolution, and then
//    nothing is written. (Not "any float change": an asynchronous schedule then held a period-2 cycle of the LM's sub-resolution
//    differences, ~0.3 µm, written every cycle for ever.)
// The release — the first write after an adjusting one — is compared at the finer of the two resolutions, so the end of a
// projection is written exactly too.
// The 5 cm RT band is retired for countable objects only; hood/table/cabinet agents keep theirs (rc::rtcov::rt_pose_moved, untouched).
// Pure and DSR-free so the tests run the agent's gate.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "countable_model.h"   // CountableState

namespace rc
{

inline constexpr float kSolidPosEps = 0.003f;   // 3 mm: the publish resolution of normal motion (a footprint point, an extent)

// The last solid written to the graph (every field from one published state), and the resolution it was written at.
struct WrittenSolid
{
    float cx = std::numeric_limits<float>::max();
    float cy = std::numeric_limits<float>::max();
    float w = std::numeric_limits<float>::max();
    float h = std::numeric_limits<float>::max();
    float H = std::numeric_limits<float>::max();
    float yaw = std::numeric_limits<float>::max();
    float base = std::numeric_limits<float>::max();   // OF1: a resting body's base b̄ (its RT z and height_m = H − b̄ move with it)
    float eps = kSolidPosEps;                         // the gate's resolution at that write (R17)
};

// Whether the solid must be (re)written. `eps`: the resolution of the state published this cycle — kSolidPosEps in normal motion,
// the projection's Projection::resolution_m while it is active (R17). `base` is read only for a resting body (rests_on):
// floor-anchored and hanging bodies carry their base in H.
inline bool solid_changed(const CountableState& s, float base, bool rests_on, const WrittenSolid& last, float eps = kSolidPosEps)
{
    const float e = std::min(eps, last.eps);   // the release of a projection is compared at the finer resolution
    const float dyaw = static_cast<float>(std::remainder(double(s.yaw) - double(last.yaw), 2.0 * std::numbers::pi));
    const float corner = std::hypot(s.cx - last.cx, s.cy - last.cy) + 0.5f * std::hypot(s.w, s.h) * std::abs(dyaw);
    return not (corner <= e) or   // (written as not ≤ so a first write against FLT_MAX — an inf/NaN corner — always passes)
           std::abs(s.w - last.w) > e or
           std::abs(s.h - last.h) > e or
           std::abs(s.countable_height - last.H) > e or
           (rests_on and std::abs(base - last.base) > e);
}

inline WrittenSolid written_solid_of(const CountableState& s, float base, float eps = kSolidPosEps)
{
    return {s.cx, s.cy, s.w, s.h, s.countable_height, s.yaw, base, eps};
}

}  // namespace rc
