/*
 * countable_wall_mount.h — what the room says of an object that HANGS FLUSH on one of its walls (a mirror, a hood). Pure (no DSR, no belief).
 *
 * "At the wall" and "not inside the room" argue against furniture that stands on the floor; for a mounted body the wall is where it belongs.
 * Two places read the room: the birth (wall_birth_support) and the keep decision (countable_existence_step.h, mounted_in_room). Both have
 * the form 1 - (1 - old)(1 - p_flush * mounted), so a class that is not mounted (p_flush = 0) keeps the old number exactly, and no class
 * gets less than before. Found live 12-29 (ncMirror2). LIKELIHOOD.md 3.4.2.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Dense>

namespace rc
{

struct WallMount
{
    float p_flush      = 0.0f;   // P(on a wall), the class's own placement prior; 0: not mounted
    float depth_m      = 0.0f;   // how far its body stands out from the wall, mean and std
    float depth_std_m  = 0.0f;
    float standoff_m   = 0.0f;   // gap behind the body
    float look_std_m   = 0.0f;   // the position error all points of one look share (Model.AI2CommonModePosStd)
    float wall_std_m   = 0.0f;   // the wall line's own error (kRoomCornerSigmaStandInM)
};

struct OutlineDistance { float d = 0.0f; Eigen::Vector2f n = Eigen::Vector2f::Zero(); };   // signed (inside positive); n: unit, along the shortest way

inline OutlineDistance outline_distance(const std::vector<Eigen::Vector2f>& room, const Eigen::Vector2f& q)
{
    bool inside = false;
    float d2 = std::numeric_limits<float>::max();
    Eigen::Vector2f n = Eigen::Vector2f::Zero();
    for (std::size_t i = 0, j = room.size() - 1; i < room.size(); j = i++)
    {
        const Eigen::Vector2f &a = room[i], &b = room[j];
        if ((a.y() > q.y()) != (b.y() > q.y()) and q.x() < (b.x() - a.x()) * (q.y() - a.y()) / (b.y() - a.y() + 1e-12f) + a.x())
            inside = not inside;
        const Eigen::Vector2f ab = b - a;
        const float l2 = ab.squaredNorm();
        if (l2 < 1e-8f) continue;
        const Eigen::Vector2f v = q - a - std::clamp((q - a).dot(ab) / l2, 0.0f, 1.0f) * ab;
        if (v.squaredNorm() < d2) { d2 = v.squaredNorm(); n = d2 > 0.0f ? Eigen::Vector2f(v.normalized()) : Eigen::Vector2f(-ab.y(), ab.x()).normalized(); }
    }
    return {(inside ? 1.0f : -1.0f) * std::sqrt(d2), n};
}

// The room's factor in [0,1] on the birth evidence of a detection centred at q. FREE: 1 well inside, falling to 0 over `reach` at the outline,
// 0 outside: at the wall, the wall explains it. MOUNTED: the object's seen points lie between half its depth (a side, the underside) and its
// front face: distance ~ N(standoff + 3/4 depth, depth^2/48 + depth_std^2 + wall^2 + look^2). A deep body's detection ON the wall stays the wall's.
inline float wall_birth_support(const std::vector<Eigen::Vector2f>& room, const Eigen::Vector2f& q, float reach, const WallMount& m)
{
    if (room.size() < 3) return 1.0f;   // no room model: the room asserts nothing
    const float d = outline_distance(room, q).d, r = std::max(1e-3f, reach);
    const float free = d > 0.0f ? 1.0f - std::exp(-d * d / (2.0f * r * r)) : 0.0f;
    if (not (m.p_flush > 0.0f)) return free;
    const float e = d - (m.standoff_m + 0.75f * m.depth_m);
    const float var = m.depth_m * m.depth_m / 48.0f + m.depth_std_m * m.depth_std_m + m.wall_std_m * m.wall_std_m + m.look_std_m * m.look_std_m;
    return 1.0f - (1.0f - free) * (1.0f - m.p_flush * std::exp(-e * e / (2.0f * var)));
}

// P(the body belongs to the room), `in` being its centre's mass inside the outline. A mounted body's centre stands half its depth off the wall,
// centimetres, less than the line is known to: which side of the line it falls on says nothing. Distance ~ N(standoff + depth/2,
// depth_std^2/4 + wall^2 + the pose belief across the wall).
inline float mounted_in_room(float in, const std::vector<Eigen::Vector2f>& room, const Eigen::Vector2f& centre, const Eigen::Matrix2f& P, const WallMount& m)
{
    if (room.size() < 3 or not (m.p_flush > 0.0f)) return in;
    const auto [d, n] = outline_distance(room, centre);
    const float e = d - (m.standoff_m + 0.5f * m.depth_m);
    const float var = 0.25f * m.depth_std_m * m.depth_std_m + m.wall_std_m * m.wall_std_m + std::max(0.0f, n.dot(P * n));
    return 1.0f - (1.0f - in) * (1.0f - m.p_flush * std::exp(-e * e / (2.0f * var)));
}

}  // namespace rc
