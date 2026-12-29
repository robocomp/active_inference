/*
 * countable_pose_cov.h — the belief's Σ as the consumers get it (CS1, 2026-12-10). Header-only, pure (Eigen + rt_covariance_block.h).
 *
 * THE FAULT (fable engine review 3.1): the RT block carried only cfg.rt_cov_scale·diag(Σ) while size_std_m carried the raw √diag(Σ).
 * Two scales for one belief, and no cross-terms: a wall-backed object's centre and depth are anti-correlated (the wall pins the back
 * face), so the FRONT face the robot can hit is far better known than either marginal says, and a consumer that adds a position
 * variance to a size variance is wrong in both directions.
 *
 * THE FIX, with the attributes that already exist: the pose block is the exact linear image of Σ (state [cx, cy, H, w, h, yaw]) under
 * the map the RT edge itself applies — x = cx, y = cy, z = z0(H) (the BASE, OF1's convention and what write_rt_pose writes: 0 for a
 * floor-anchored body, H − e for a hanging one, the support top b̄ for a resting one), yaw — INCLUDING every off-diagonal between x,
 * y, z and yaw, and the size attribute is √diag of the SAME scaled Σ. (int10 merge: CS1 had z = zc(H) = H/2 for a floor-anchored
 * body, which is not the z the edge carries; OF1 had already moved the RT z variance to the base's. A resting body's base is not a
 * DOF of θ: its variance σ_b² — the support mixture's moment-matched base variance, span.base_var — is added to var_z, uncorrelated
 * with θ, which is what the span carries.) One scale, one Σ. What the RT block cannot hold is the covariance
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
                                            const Eigen::Vector2f& chain_var, rc::countable::VerticalSpan span,
                                            float base_scale = 1.0f)
{
    const float a = span.hangs() ? 1.0f : 0.0f;                 // ∂z0/∂H: the underside H − e hangs with H; a floor or a support does not
    Eigen::Matrix<float, 3, 6> J = Eigen::Matrix<float, 3, 6>::Zero();
    J(0, 0) = 1.0f; J(1, 1) = 1.0f; J(2, 2) = a;
    Eigen::Matrix3f T = J * Ss * J.transpose();
    T(0, 0) += chain_var.x();
    T(1, 1) += chain_var.y();
    if (span.hangs()) T(2, 2) += base_scale * span.extent_var;    // the underside H − e: e is learned beside θ (0 for a class constant)
    if (span.rests_on()) T(2, 2) += base_scale * span.base_var;   // the support top's own variance (rc::rt_var_z), on the same scale
    rc::rtcov::Se3Var v = rc::rtcov::Se3Var::from_translation_block(T, yaw_marginal_var);
    v.xyz_yaw = J * Ss.col(5);
    v.has_xyz_yaw = true;
    return v;
}

}  // namespace rc
