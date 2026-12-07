/*
 * countable_motion.h — the camera's TIMING ERROR under ego-motion: its mean (a bias, compensated) and its spread (a fresh
 * common-mode), and what the spread leaves of a frame's information. Pure: no DSR, no Qt; the fitter calls it for an instance's
 * frame AND for a raw mask slice at birth; fitter_self_test and motion_weight_test drive it.
 *
 * THE PHYSICS (BB2 round 1, 2026-12-07; replaces the tuned MotionCm* form, review task-BB2-review.md Q1/Q2/I4).
 * A mask is registered against the camera pose at its CAPTURE STAMP t, but its pixels were exposed at t + δ. Every point c of the
 * mask (relative to the camera, room axes) is then registered displaced by the camera's own motion over δ:
 *         Δp = −δ·u(c),   u(c) = v + ω ẑ × c,
 * v the camera origin's velocity and ω its yaw rate (planar robot: the rotation is about the room z). Over the object this is a
 * RIGID move: a translation of the object centre by −δ·u(c_centre) and a turn by −δ·ω. It changes no extent. So, with
 * δ ~ N(δ̄, τ²) re-drawn every frame (ρ = 0):
 *   - the mean δ̄ is a BIAS: compensate it, p ← p + δ̄·u(p − camera) (lag_shift), do not cover it with variance;
 *   - the spread τ is the fresh common-mode: Var(centre) = τ²·u uᵀ (its x and y marginals are staged, the diagonal of a rank-one
 *     matrix), Var(yaw) = τ²ω², Var(size) = 0 from timing. The only motion term on extent is exposure blur, (dot_d·T_exp)²/12:
 *     common_mode_vars takes it as `blur_var`. The fitter passes 0, flagged: the retina publishes only the SUM of its blur and
 *     its own (unmeasured, σ_t = 10 ms) timing jitter as motion_var, so routing motion_var would bring back a second timing
 *     model; Webots renders no blur, and on the ZED at T_exp of a few ms it is ≤ 1 mm at 0.5 m/s, far under the 2.9 cm boundary
 *     error. The clean source is the retina publishing its blur alone (or T_exp in the media descriptor).
 * At v = ω = 0 every term is exactly 0 and lag_shift adds exactly 0, so a STILL frame is bit-identical to the still branch.
 *
 * THE NUMBERS ARE MEASURED (docs/superpowers/results/2026-12-07-camera-timing.md, room_concept/estimation_scripts/scripts/
 * camera_timing.py; bedpilot3 P01–P04, base-world dev runs, pure-rotation spans of static labels; referenced to the localisation
 * estimate — the pose the engine registers with): mean lag δ̄ = +6.4 ms (95 % [+2.9, +10.3]), jitter τ = 5.1 ms (95 % [4.0, 6.1]).
 * Against the Webots ground truth (the camera alone): δ̄ = +2.8 ms [+0.2, +5.7], τ = 6.4 ms [4.2, 7.8]. They replace four
 * unmeasured constants (MotionCm{Pos,Size,Yaw}Gain, AI2AngLeverM) and the periphery factor (which zeroed the optical axis).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <Eigen/Core>

namespace rc::motion_cm
{

// The ZED mask timing error relative to the localisation pose (see the header): mean lag and zero-mean jitter, seconds.
inline constexpr float kZedMaskLagS    = 0.0064f;
inline constexpr float kZedMaskJitterS = 0.0051f;

// The camera's planar twist in the room frame: origin velocity (m/s) and yaw rate about room z (rad/s, CCW +).
struct Twist
{
    Eigen::Vector3f v = Eigen::Vector3f::Zero();
    float wz = 0.0f;
};

// Velocity of a camera-attached point at c (relative to the camera origin, room axes): u = v + ω ẑ × c.
inline Eigen::Vector3f point_rate(const Twist& t, const Eigen::Vector3f& c)
{
    return t.v + Eigen::Vector3f(-t.wz * c.y(), t.wz * c.x(), 0.0f);
}

// The bias correction: the displacement that moves a point registered at the stamp to where the mean exposure instant puts it.
inline Eigen::Vector3f lag_shift(const Twist& t, const Eigen::Vector3f& c, float lag_s)
{
    return lag_s * point_rate(t, c);
}

struct Vars { float pos_x = 0.0f, pos_y = 0.0f, size = 0.0f, yaw = 0.0f; };   // m², m², m², rad²

// The fresh (ρ = 0) timing common-mode of one frame whose object centre sits at c from the camera, plus the retina's per-mask
// exposure blur on extent.
inline Vars common_mode_vars(const Twist& t, const Eigen::Vector3f& c, float jitter_s, float blur_var)
{
    const Eigen::Vector3f u = point_rate(t, c);
    const float j2 = jitter_s * jitter_s;
    return {j2 * u.x() * u.x(), j2 * u.y() * u.y(), std::max(0.0f, blur_var), j2 * t.wz * t.wz};
}

// The share of a frame's position information the timing common-mode leaves, relative to the same frame taken still. A frame of
// N points whose shared error has variance s per axis carries, as N grows, information 1/s on that axis; the fresh variance m
// makes it 1/(s + m). The frame's share is the mean over the two position axes of s/(s + m_axis) ∈ (0, 1]: exactly 1 still, never
// 0 at a finite speed, smooth in speed, range and bearing. s ≤ 0 (no static shared error staged) ⇒ undefined; return 1 when the
// motion variance is 0 and 0 otherwise (the limit s → 0⁺), a degenerate-input guard, not a threshold.
inline float frame_information_fraction(float static_var, const Vars& m)
{
    const float mx = std::max(0.0f, m.pos_x), my = std::max(0.0f, m.pos_y);
    if (mx == 0.0f and my == 0.0f) return 1.0f;
    if (not (static_var > 0.0f)) return 0.0f;
    return 0.5f * (static_var / (static_var + mx) + static_var / (static_var + my));
}

}   // namespace rc::motion_cm
