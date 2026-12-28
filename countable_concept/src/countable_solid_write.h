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
// moved; the extents and a resting body's base are compared one by one. The resolution e depends on what is published
// (R18, owner 12-12, replacing R17's solver-resolution gate):
//  · NORMAL MOTION (no projection active): e = 3 mm (kSolidPosEps), the existing publish resolution — the gate that already froze
//    the mesh against viewer jitter, no new constant.
//  · ADJUSTING (this object's NI projection is active: a pair penetrates at θ̂, so θ_pub ≠ θ̂): e = (1 − ρ)·3 mm, ρ = √s_o the
//    bound on the agents' contraction this block can state alone (Projection::rho_bound, s_o its share). WHY: the neighbours
//    project against this solid AS WRITTEN, so the agents iterate w ← T(w) through the gate; a gate that holds back up to e leaves
//    the written fixed point within e/(1 − ρ) of the true one (|w − x*| ≤ e + ρ|w − x*|), i.e. within the same 3 mm as normal
//    motion. A plain 3 mm gate froze the descent up to 3 mm/(1 − ρ) away — 0.5 σ, order- and schedule-dependent (review v3-P1
//    C1); a gate at the solver's resolution (R17) was below the float ulp at room coordinates, and with θ̂ changing every update
//    it rewrote RT + mesh at 10–20 Hz for ever (final review v3.1 I1). At (1 − ρ)·3 mm the contraction's steps fall below e
//    within log((1 − ρ)e/|x₀ − x*|)/log ρ rounds and then nothing is written.
// The release — the first write after an adjusting one — is compared at the finer of the two resolutions, so the end of a
// projection is written too.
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
    float eps = kSolidPosEps;                         // the gate's resolution at that write (R18)
};

// Whether the solid must be (re)written. `eps`: the resolution of the state published this cycle — kSolidPosEps in normal motion,
// (1 − Projection::rho_bound)·kSolidPosEps while the projection is active (R18). `base` (the body's underside) is read only when it
// moves on its own (`base_moves`): a resting body, or a hanging one that learns its own height. The others carry their base in H.
inline bool solid_changed(const CountableState& s, float base, bool base_moves, const WrittenSolid& last, float eps = kSolidPosEps)
{
    const float e = std::min(eps, last.eps);   // the release of a projection is compared at the finer resolution
    const float dyaw = static_cast<float>(std::remainder(double(s.yaw) - double(last.yaw), 2.0 * std::numbers::pi));
    const float corner = std::hypot(s.cx - last.cx, s.cy - last.cy) + 0.5f * std::hypot(s.w, s.h) * std::abs(dyaw);
    return not (corner <= e) or   // (written as not ≤ so a first write against FLT_MAX — an inf/NaN corner — always passes)
           std::abs(s.w - last.w) > e or
           std::abs(s.h - last.h) > e or
           std::abs(s.countable_height - last.H) > e or
           (base_moves and std::abs(base - last.base) > e);
}

inline WrittenSolid written_solid_of(const CountableState& s, float base, float eps = kSolidPosEps)
{
    return {s.cx, s.cy, s.w, s.h, s.countable_height, s.yaw, base, eps};
}

}  // namespace rc
