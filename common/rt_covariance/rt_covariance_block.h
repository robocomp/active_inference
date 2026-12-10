/*
 * rt_covariance_block.h — the PURE half of rt_covariance.h: the 6×6 layout, the Se3Var that describes one object's pose
 * uncertainty, the block builder and its reader. No DSR, no Qt: the controller's obstacle tracker, the agents' graph reader and the
 * tests all use it, and a test can round-trip a block without a graph. rt_covariance.h (the publisher) includes it.
 *
 * ★CS1 (2026-12-10): THE BLOCK IS NO LONGER DIAGONAL-ONLY. A belief's pose covariance is not diagonal (a wall-backed object's centre
 * and depth are anti-correlated; a ray-ish view smears x and y together; yaw couples to position), and a consumer that gets only the
 * marginals cannot tell a long thin uncertainty from a round one. Se3Var now carries the translation block (xyz, already there) AND its
 * covariance with yaw (xyz_yaw); the builder writes both triangles so the block is symmetric.
 */
#pragma once

#include <cmath>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Dense>

namespace rc::rtcov {

inline constexpr int   kBlockSize = 36;      // 6×6 row-major, matches RT_COVARIANCE_BLOCK_SIZE in cortex
// Roll/pitch of an object standing on the floor: pinned by the geometry, σ ≈ 1.3°. See the header note.
inline constexpr float kFlatRollPitchVar = 5e-4f;

// The six diagonal variances, in the order the block expects. Units: m² for x/y/z, rad² for roll/pitch/yaw.
struct Se3Var
{
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float roll = kFlatRollPitchVar, pitch = kFlatRollPitchVar, yaw = 0.0f;

    // ★OPTIONAL FULL TRANSLATION BLOCK, cross-terms included. A belief's position covariance is NOT
    // diagonal: an object seen down a long sightline is far more uncertain ALONG the ray than across it,
    // and that correlation is precisely what a planner needs in order to inflate in the right direction
    // instead of inflating a circle. Four agents published the diagonal only and threw the correlation
    // away; bottle_concept was already publishing the whole 3×3 and would have LOST that had this been
    // unified downward to the common shape. Union, not intersection — so the block is carried here and
    // every agent can start supplying one.
    Eigen::Matrix3f xyz = Eigen::Matrix3f::Zero();
    bool            has_xyz = false;

    // Build from a full translation covariance (m²). yaw_var is the object's own rotational uncertainty;
    // roll/pitch default to the floor prior, which is the right claim for anything standing on a surface.
    static Se3Var from_translation_block(const Eigen::Matrix3f& C, float yaw_var,
                                         float rp_var = kFlatRollPitchVar)
    {
        Se3Var v;
        v.x = C(0, 0); v.y = C(1, 1); v.z = C(2, 2);
        v.roll = rp_var; v.pitch = rp_var; v.yaw = yaw_var;
        v.xyz = C; v.has_xyz = true;
        return v;
    }

    // ★CS1: the translation↔yaw cross-covariance (m·rad), when the agent's belief has one. Without it the block says "position and
    // heading are independent", which is a claim, and a wrong one for any object whose yaw is fitted from the same edges as its centre.
    Eigen::Vector3f xyz_yaw = Eigen::Vector3f::Zero();
    bool            has_xyz_yaw = false;

    // The self-gate reads the TRANSLATION+YAW trace only: roll/pitch are a constant prior here, so folding
    // them in would add a fixed offset that dilutes the relative change test below.
    float trace() const { return x + y + z + yaw; }
};

// The 36-float row-major block of `v`: translation block (full when carried, else its diagonal), the translation↔yaw column and row
// (when carried), roll/pitch/yaw on the diagonal. Symmetric by construction.
inline std::vector<float> block(const Se3Var& v)
{
    std::vector<float> cov(kBlockSize, 0.0f);
    if (v.has_xyz)                       // full translation block, correlations preserved
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cov[r * 6 + c] = v.xyz(r, c);
    else                                 // diagonal only (cross-terms unmodelled by this agent)
    {
        cov[0 * 6 + 0] = v.x;
        cov[1 * 6 + 1] = v.y;
        cov[2 * 6 + 2] = v.z;
    }
    cov[3 * 6 + 3] = v.roll;
    cov[4 * 6 + 4] = v.pitch;
    cov[5 * 6 + 5] = v.yaw;
    if (v.has_xyz_yaw)
        for (int r = 0; r < 3; ++r)
            cov[r * 6 + 5] = cov[5 * 6 + r] = v.xyz_yaw(r);
    return cov;
}

// The room-frame position covariance [[xx, xy], [xy, yy]] of a published block (m²). Reads BOTH off-diagonals and averages them (a
// well-formed block has them equal); nullopt for a block of the wrong size or with a non-finite / negative-variance entry.
inline std::optional<Eigen::Matrix2f> position_cov_xy(std::span<const float> c)
{
    if (c.size() != static_cast<std::size_t>(kBlockSize)) return std::nullopt;
    const float xx = c[0], xy = 0.5f * (c[1] + c[6]), yy = c[7];
    if (not (std::isfinite(xx) and std::isfinite(xy) and std::isfinite(yy)) or xx < 0.f or yy < 0.f) return std::nullopt;
    Eigen::Matrix2f m;
    m << xx, xy, xy, yy;
    return m;
}

}  // namespace rc::rtcov
