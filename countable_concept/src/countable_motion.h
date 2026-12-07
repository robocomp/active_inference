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
 *   - the mean δ̄ is a BIAS: compensate it, p ← p + δ̄·u(p − camera) (lag_shift);
 *   - what we do NOT know of the lag is a VARIANCE (review N4): the jitter τ about a run's mean, and the run's mean itself, which
 *     moves between runs (sd 4.3 ms over bedpilot3's four) — a lag we cannot tell for the next run is not a bias to subtract.
 *     The timing variance is τ_eff² = τ² + var(δ̄_run) (kZedMaskTimingStdS). ⚠ Staged as a FRESH common-mode, as the ruling
 *     states: the run's share is really persistent within a run (ρ = 1 between its frames), so a long parked run of frames
 *     over-counts it; it matters only while moving (it multiplies u), where consecutive frames see different u.
 *   - the timing common-mode is the full rank-one block Var(centre) = τ_eff²·u uᵀ in (cx, cy) (review N2: the per-axis marginals
 *     made the weight depend on the room's orientation), Var(yaw) = τ_eff²ω² (staged on its own, as the ruling gives it — the
 *     centre–yaw cross terms of the same δ are left out, flagged), Var(size) = 0 from timing. The only motion term on extent is exposure blur, (dot_d·T_exp)²/12:
 *     common_mode_vars takes it as `blur_var`. The fitter passes 0, flagged: the retina publishes only the SUM of its blur and
 *     its own (unmeasured, σ_t = 10 ms) timing jitter as motion_var, so routing motion_var would bring back a second timing
 *     model; Webots renders no blur, and on the ZED at T_exp of a few ms it is ≤ 1 mm at 0.5 m/s, far under the 2.9 cm boundary
 *     error while driving (a spin at ω moves an image point at ω·r: at 1 rad/s and r = 1 m that is ~T_exp/12^½ · 1 m/s, a few
 *     mm — still under the boundary error, but no longer ≤ 1 mm; review M-c). The clean source is the retina publishing its blur
 *     alone (or T_exp in the media descriptor).
 * At EXACTLY zero twist (v = 0 and ω = 0) every term is 0 and lag_shift adds exactly 0, so such a frame is bit-identical to the
 * still branch (review M-d: a merely slow frame is not).
 *
 * THE NUMBERS ARE MEASURED (docs/superpowers/results/2026-12-07-camera-timing.md, room_concept/estimation_scripts/scripts/
 * camera_timing.py; bedpilot3 P01–P04, base-world dev runs, pure-rotation spans of static labels; referenced to the localisation
 * estimate — the pose the engine registers with; round 2: the ZED mount 7.5 cm BEHIND the centre, intervals from a run-level
 * bootstrap): mean lag δ̄ = +7.5 ms (95 % [+2.3, +12.7]), jitter τ = 5.4 ms [3.1, 7.1], run means +7.9 / +1.7 / +9.3 / +12.0 ms
 * (sd 4.3 ms), τ_eff = 7.0 ms [4.7, 11.5]. Against the Webots ground truth (the camera alone): δ̄ = +2.1 ms [−0.6, +7.2],
 * τ = 6.6 ms, τ_eff = 7.3 ms. They replace four unmeasured constants (MotionCm{Pos,Size,Yaw}Gain, AI2AngLeverM) and the
 * periphery factor (which zeroed the optical axis).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <Eigen/Core>

namespace rc::motion_cm
{

// The ZED mask timing error relative to the localisation pose (see the header): mean lag and zero-mean jitter, seconds.
inline constexpr float kZedMaskLagS       = 0.0075f;   // δ̄, pooled
inline constexpr float kZedMaskJitterS    = 0.0054f;   // τ, about a run's mean (reported; the model reads kZedMaskTimingStdS)
inline constexpr float kZedMaskLagRunStdS = 0.0043f;   // sd of the run means δ̄_run
// τ_eff = (τ² + var(δ̄_run))^½: the whole timing uncertainty the fresh common-mode carries (6.9 ms from the rounded parts; the
// script's unrounded 7.0 ms).
inline const float kZedMaskTimingStdS = std::sqrt(kZedMaskJitterS * kZedMaskJitterS + kZedMaskLagRunStdS * kZedMaskLagRunStdS);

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

// pos_x, pos_y, pos_xy: the centre's 2×2 block (m²); size (m²); yaw (rad²).
struct Vars { float pos_x = 0.0f, pos_y = 0.0f, size = 0.0f, yaw = 0.0f, pos_xy = 0.0f; };

// The fresh (ρ = 0) timing common-mode of one frame whose object centre sits at c from the camera, plus the retina's per-mask
// exposure blur on extent.
inline Vars common_mode_vars(const Twist& t, const Eigen::Vector3f& c, float jitter_s, float blur_var)
{
    const Eigen::Vector3f u = point_rate(t, c);
    const float j2 = jitter_s * jitter_s;
    return {j2 * u.x() * u.x(), j2 * u.y() * u.y(), std::max(0.0f, blur_var), j2 * t.wz * t.wz, j2 * u.x() * u.y()};
}

// The share of a frame's position information the timing common-mode leaves, relative to the same frame taken still. A frame of
// N points whose shared error has covariance s·I carries, as N grows, information (s·I)⁻¹; the rank-one timing block M = τ²u uᵀ
// makes it (s·I + M)⁻¹. Relative to still, s·(s·I + M)⁻¹ has eigenvalue 1 across u and s/(s + τ²‖u‖²) along it; the frame's
// share is their mean, ½(1 + s/(s + m)), m = tr M = τ²‖u‖² ∈ (½, 1]: exactly 1 still, smooth in speed, range and bearing, and
// independent of how the room's axes are turned (review N2 — the per-axis form was not). It never falls below ½: timing blurs the
// centre along the motion only, and the frame still fixes it across. s ≤ 0 (no static shared error staged) ⇒ the limit s → 0⁺,
// ½ when moving, 1 still: a degenerate-input guard, not a threshold.
inline float frame_information_fraction(float static_var, const Vars& m)
{
    const float tr = std::max(0.0f, m.pos_x) + std::max(0.0f, m.pos_y);
    if (tr == 0.0f) return 1.0f;
    if (not (static_var > 0.0f)) return 0.5f;
    return 0.5f * (1.0f + static_var / (static_var + tr));
}

}   // namespace rc::motion_cm
