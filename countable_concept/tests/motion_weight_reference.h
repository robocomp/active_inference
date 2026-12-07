// motion_weight_reference.h — the birth frame weight, written out from the physics INDEPENDENTLY of the engine (countable_motion.h,
// CountableFitter::frame_weight). Used by motion_weight_test (its NEW engine's birth weight) and by fitter_self_test, which checks
// that the fitter's own frame_weight equals it: putting a binary gate back into the fitter (a moving off-centre frame → 0) turns
// that test red.
//
// A frame exposed at t + δ, δ ~ N(δ̄, τ_eff²), registered at t: the object centre c (from the camera) is displaced by
// −δ(v + ω ẑ × c). After the mean is compensated the shared error of the centre is the rank-one 2×2 block τ²·u uᵀ,
// u = v + ω ẑ × c. A still frame's shared error is s·I; the frame's information relative to still, s·(s·I + τ²u uᵀ)⁻¹, has
// eigenvalues 1 (across u) and s/(s + τ²‖u‖²) (along u), and the weight is their mean (BB2 round 2, review N2: rotation-
// invariant; round 1's per-axis mean was not). Untruncated only (a truncated mask never births: weight 0).
#pragma once

#include <Eigen/Core>

namespace motion_weight_reference
{
inline float weight(const Eigen::Vector2f& v, float wz, const Eigen::Vector2f& centre_from_camera, float tau, float s,
                    bool truncated)
{
    if (truncated) return 0.0f;
    const float ux = v.x() - wz * centre_from_camera.y();
    const float uy = v.y() + wz * centre_from_camera.x();
    const float m = tau * tau * (ux * ux + uy * uy);
    if (m == 0.0f) return 1.0f;
    return 0.5f * (1.0f + s / (s + m));
}
}   // namespace motion_weight_reference
