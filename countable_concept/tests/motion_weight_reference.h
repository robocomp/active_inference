// motion_weight_reference.h — the birth frame weight, written out from the physics INDEPENDENTLY of the engine (countable_motion.h,
// CountableFitter::frame_weight). Used by motion_weight_test (its NEW engine's birth weight) and by fitter_self_test, which checks
// that the fitter's own frame_weight equals it: putting a binary gate back into the fitter (a moving off-centre frame → 0) turns
// that test red.
//
// A frame exposed at t + δ, δ ~ N(δ̄, τ²), registered at t: the object centre c (from the camera) is displaced by −δ(v + ω ẑ × c).
// After the mean is compensated the shared error per axis has variance τ²u_x², τ²u_y², u = v + ω ẑ × c. A still frame's shared
// error is s per axis; the frame's information share on an axis is s/(s + τ²u_axis²), and the weight is their mean. Untruncated
// only (a truncated mask never births: weight 0).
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
    const float mx = tau * tau * ux * ux, my = tau * tau * uy * uy;
    if (mx == 0.0f and my == 0.0f) return 1.0f;
    return 0.5f * (s / (s + mx) + s / (s + my));
}
}   // namespace motion_weight_reference
