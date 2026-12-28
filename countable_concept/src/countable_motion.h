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
 *     The per-frame timing variance is τ_eff² = τ² + var(δ̄_run) (kZedMaskTimingStdS). The two shares are staged DIFFERENTLY
 *     in the update (BB2 round 3, review I-C): the jitter τ is the fresh common-mode (re-drawn every frame); the run share is ONE
 *     draw per run with loading −u_k on frame k, which does not average down over a run's frames — staged as a variance that
 *     only GROWS on the persistent camera bias b_cam (run_share_vars → FrameLatents::run_cam: the engine adds the excess of
 *     σ_run²‖u_k‖² over what it already carries, isotropic on the centre). Round 2 staged it fresh, which was OVER-confident
 *     when u is steady (an in-place spin, a straight drive: N frames averaged it to σ_run²u uᵀ/N; ~1.2 cm left out on the bed
 *     spin). ⚠ FLAGGED, the exact form is a scalar persistent latent e_run with loading −u_k (one more engine latent); the
 *     non-averaging growth is its stand-in: isotropic (≥ σ_run²u uᵀ in every direction) and ratcheted to the largest ‖u‖ so far.
 *     It is conservative — never over-confident, up to ×(‖u‖max/‖u‖)² under-confident — ONLY AT ρ_cam = 1 (re-review 3, I-2).
 *     The run part is staged on b_cam and decays with b_cam's own ρ_cam² (predict_block: Var = ρ²P + (1 − ρ²)σ_b²; run_staged_
 *     decays by the same ρ²), so its lag-1 correlation is ρ_cam, whereas the truth's run share has correlation 1 for the whole run
 *     whatever the view. At ρ_cam < 1 — which stage_persistent sets whenever the camera's viewpoint separation from its anchor grows,
 *     i.e. the MOVING case — the staged run part is an AR(1) that decorrelates at b_cam's rate and averages down along u over a long
 *     steady-u run (toward σ_run²(1 + ρ)/(N(1 − ρ))), where isotropy adds no margin: OVER-confident along u there. The harness pins
 *     ρ_cam = 1, so no graded number covers it. Exposure: the flagged continuous path only (the default path stages run_cam = 0),
 *     magnitude ≤ the run share (≈ 1.2 cm on the bed spin). The fix (ledgered, after the freeze): the exact scalar latent e_run,
 *     loading −u_k on the camera's centre and −ω_k on its yaw, carried with ρ = 1 for the run — which also loads 0 on a still
 *     frame (the stand-in keeps its excess on b_cam into still frames while parked, re-review 3 m-2).
 *     The birth weight, a per-frame quantity, reads the per-frame marginal τ_eff.
 *   - the timing common-mode is the full rank-one block Var(centre) = τ_eff²·u uᵀ in (cx, cy) (review N2: the per-axis marginals
 *     made the weight depend on the room's orientation), Var(yaw) = τ_eff²ω² (staged on its own, as the ruling gives it), Var(size)
 *     = 0 from timing. ⚠ FLAGGED (review m3): the centre–yaw cross terms of the same δ are an OMISSION, not a bound — the true
 *     block is τ²[u; ω][u; ω]ᵀ, the staged one blockdiag(τ²u uᵀ, τ²ω²), their difference indefinite: along a direction where
 *     a·u and b·ω share a sign the staged variance is down to ½ of the true one (up to ×2 under). A PSD bound needing no engine
 *     term is 2·blockdiag; the exact form a 3×3 fresh block. The only motion term on extent is exposure blur, (dot_d·T_exp)²/12:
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
#include <cstdint>
#include <limits>
#include <Eigen/Core>

namespace rc::motion_cm
{

// The ZED mask timing error relative to the localisation pose (see the header): mean lag and zero-mean jitter, seconds.
inline constexpr float kZedMaskLagS       = 0.0075f;   // δ̄, pooled
inline constexpr float kZedMaskJitterS    = 0.0054f;   // τ, about a run's mean: the update's FRESH share (round 3)
inline constexpr float kZedMaskLagRunStdS = 0.0043f;   // sd of the run means δ̄_run: the update's PERSISTENT share (round 3)
// τ_eff = (τ² + var(δ̄_run))^½: the whole per-frame timing uncertainty (the birth weight's) (6.9 ms from the rounded parts; the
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
// makes it (s·I + M)⁻¹. Relative to still, s·(s·I + M)⁻¹ has eigenvalue 1 across u and s/(s + τ²‖u‖²) along it.
// A CHOICE (review m2), not "the" information share: the weight is the normalised TRACE of that ratio over the CENTRE block,
// ½(1 + s/(s + m)), m = tr M = τ²‖u‖², because birth's association is on (cx, cy) — the centre is what a birth look must fix.
// Yaw is left out (association does not read it). The determinant form, s/(s + m) here, is rejected: it counts the one blurred
// direction as the whole frame lost, so a fast pass would weigh nearly 0 although it still fixes the centre across the motion.
// The ½ MINIMUM is the count of the two centre DOFs: timing is rank one, it can take at most one of the two (the one along u),
// and the trace over two DOFs keeps the other's 1. So the weight lies in (½, 1]: exactly 1 still, smooth in speed, range and
// bearing, and independent of how the room's axes are turned (review N2 — the per-axis form was not). s ≤ 0 (no static shared
// error staged) ⇒ the limit s → 0⁺, ½ when moving, 1 still: a degenerate-input guard, not a threshold.
inline float frame_information_fraction(float static_var, const Vars& m)
{
    const float tr = std::max(0.0f, m.pos_x) + std::max(0.0f, m.pos_y);
    if (tr == 0.0f) return 1.0f;
    if (not (static_var > 0.0f)) return 0.5f;
    return 0.5f * (1.0f + static_var / (static_var + tr));
}

// The run-persistent share of the lag (review I-C): its variance at a frame whose object centre sits at c — σ_run²‖u(c)‖² on the
// centre (isotropic, see the header), σ_run²ω² on yaw. Exactly 0 at zero twist.
struct RunVars { float pos = 0.0f, yaw = 0.0f; };
inline RunVars run_share_vars(const Twist& t, const Eigen::Vector3f& c, float run_std_s)
{
    const Eigen::Vector3f u = point_rate(t, c);
    const float r2 = run_std_s * run_std_s;
    return {r2 * (u.x() * u.x() + u.y() * u.y()), r2 * t.wz * t.wz};
}

// Is the robot standing still? The owner's rule (2026-12-28): the shape an object is given out with changes only then
// (countable_given_shape.h). The rule is categorical, so this is a switch and not a variance: a wide variance on the size makes the
// change slower, it does not forbid it.
// ⚠ THRESHOLDS (flagged, CLAUDE.md): kRestLinMps / kRestAngRadps separate a parked robot's localisation jitter from motion. A localised
// pose is never exactly still: parked in ncVanity1, 90 % of the samples read below 3.6 mm/s and 2.3 mrad/s; a commanded move is above
// 5 cm/s or 5 crad/s. Any level between the two gives the same answer.
inline constexpr float kRestLinMps = 0.01f, kRestAngRadps = 0.01f;
inline bool at_rest(float lin_mps, float ang_radps)   // not finite ⇒ not known to be still
{
    return std::abs(lin_mps) <= kRestLinMps and std::abs(ang_radps) <= kRestAngRadps;
}

}   // namespace rc::motion_cm
