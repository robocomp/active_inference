/*
 * countable_pose_cov.h — the belief's Σ as the consumers get it (CS1, 2026-12-10). Header-only, pure (Eigen + rt_covariance_block.h).
 *
 * THE FAULT (fable engine review 3.1): the RT block carried only cfg.rt_cov_scale·diag(Σ) while size_std_m carried the raw √diag(Σ).
 * Two scales for one belief, and no cross-terms: a wall-backed object's centre and depth are anti-correlated (the wall pins the back
 * face), so the FRONT face the robot can hit is far better known than either marginal says, and a consumer that adds a position
 * variance to a size variance is wrong in both directions.
 *
 * THE FIX, with the attributes that already exist: the pose block is the exact linear image of Σ (state [cx, cy, H, w, h, yaw]) under
 * the map the RT edge itself applies — x = cx, y = cy, z = zc(H) = dzc_dH·H, yaw — INCLUDING every off-diagonal between x, y, z and
 * yaw, and the size attribute is √diag of the SAME scaled Σ. One scale, one Σ. What the RT block cannot hold is the covariance
 * BETWEEN position and SIZE (cx↔h): that needs a new attribute (per-face variances), reported rather than invented here.
 *
 * Added after the map, unchanged: the localisation/chain variance on x, y (independent of the object's own belief), and the yaw
 * MARGINAL variance (within-mode Σ(5,5) plus the discrete-mode entropy) on the yaw diagonal — adding a non-negative number to one
 * diagonal entry keeps the block positive semi-definite.
 */
#pragma once

#include <Eigen/Core>

#include "../../common/rt_covariance/rt_covariance_block.h"
#include "countable_vertical_span.h"

namespace rc
{

// Σ over [cx, cy, H, w, h, yaw], scaled once: what BOTH the pose block and the size std read.
inline Eigen::Matrix<float, 6, 6> scaled_covariance(const Eigen::Matrix<float, 6, 6>& S, float scale) { return scale * S; }

// The pose block's Se3Var from the already-scaled Σ.
inline rc::rtcov::Se3Var published_pose_cov(const Eigen::Matrix<float, 6, 6>& Ss, float yaw_marginal_var,
                                            const Eigen::Vector2f& chain_var, rc::countable::VerticalSpan span)
{
    const float a = static_cast<float>(span.dzc_dH());          // z = a·H: ∂zc/∂H (0.5 floor-anchored, 1 hanging)
    Eigen::Matrix<float, 3, 6> J = Eigen::Matrix<float, 3, 6>::Zero();
    J(0, 0) = 1.0f; J(1, 1) = 1.0f; J(2, 2) = a;
    Eigen::Matrix3f T = J * Ss * J.transpose();
    T(0, 0) += chain_var.x();
    T(1, 1) += chain_var.y();
    rc::rtcov::Se3Var v = rc::rtcov::Se3Var::from_translation_block(T, yaw_marginal_var);
    v.xyz_yaw = J * Ss.col(5);
    v.has_xyz_yaw = true;
    return v;
}

}  // namespace rc
