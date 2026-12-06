/*
 * countable_motion.h — the ego-motion FRESH common-mode of a camera frame, and what it leaves of the frame's information.
 * Pure: no DSR, no Qt; the fitter calls it for an instance's frame AND for a raw mask slice at birth, motion_weight_test drives it.
 *
 * BB2 (shared-engine, 2026-12-06). This replaces the binary "be-still-to-update" gate (AI2MotionConfirmOnly with the AI2Still*
 * levels and AI2MovingUpdateCenterRadius = 0.35): a moving frame whose mask centroid sat further than 0.35 from the principal
 * point was refused outright — its update became predict-only and its birth evidence 0. A low bed seen from closer than ~1.55 m
 * always sits further out than 0.35 (task-BB1-report.md), so a robot that turned or drove near it never created it.
 *
 * What the gate stood for. Under ego-motion a mask is registered against the camera pose at its capture stamp, but the pixels
 * were exposed at a slightly different instant: every point of the mask is displaced by the image flow times that timing error.
 * The displacement is SHARED by the whole mask (one timing error per frame), so it cannot average away over the mask's N
 * points — it is a common-mode error, re-drawn every frame (ρ = 0, "fresh"). Its std grows with the image-plane speed at the
 * mask, which the interaction matrix makes grow with the off-centre radius and with the angular rate (common/motion_corruption).
 * The engine has carried exactly this term since the chair port: the MotionCm* fresh common-mode,
 *         σ_mot = gain · motion_magnitude · √periphery,
 * gain an effective lag (s), motion_magnitude = max(|motion_dotd|, ego_lin + AI2AngLeverM·ego_ang) the robust image-plane speed
 * at the object (motion_dotd = Z·‖L(xn,yn,Z)·ξ‖ from the retina's interaction matrix, the ego branch for a producer that did not
 * publish it), periphery = min(1, (r / AI2PeriphRef)²). The gate refused the very frames this term already down-weights; the
 * engine's own audit (countable_fitter.cpp, F1.8) named "u_cam alone" as the gate's model replacement. BB2 applies it: the
 * update keeps every untruncated frame and lets the Woodbury marginalisation of this variance cap a moving frame's authority,
 * and birth counts a frame by the share of its information the same variance leaves (frame_information_fraction).
 *
 * ⚠ Not measured, flagged (no new constant is introduced; these are the existing rows): the gains (MotionCm{Pos,Size,Yaw}Gain,
 * an effective lag — step 0 Step 5 recorded tau_cam_s as NOT MEASURED; the only timing number on file, rt_lag_s, is stamp
 * alignment, 5-95 % = -0.043..+0.034 s), AI2AngLeverM and AI2PeriphRef.
 *
 * A STILL frame (motion_dotd = ego_lin = ego_ang = 0) has σ_mot = 0 exactly, so its update and its birth weight are bit-identical
 * to the gate's still branch.
 */
#pragma once

#include <algorithm>
#include <cmath>

namespace rc::motion_cm
{

struct Gains
{
    float pos  = 0.10f;          // Model.MotionCmPosGain  (s): position (cx, cy) std per m/s of image-plane speed
    float size = 0.20f;          // Model.MotionCmSizeGain (s): extent (w, h, H)
    float yaw  = 0.12f;          // Model.MotionCmYawGain  (rad per m/s)
    float ang_lever_m = 2.0f;    // Model.AI2AngLeverM: rad/s -> m/s for the ego branch
    float periph_ref  = 0.50f;   // Model.AI2PeriphRef: centroid radius at which the periphery factor reaches 1
};

// What the fitter knows about ONE mask's motion: the producer's per-mask corruption speed and the mask centroid radius, and the
// camera's own speeds this cycle (transform chain).
struct MotionView
{
    float motion_dotd = 0.0f;       // Z·‖ṡ‖ (m/s), retina interaction matrix at the mask centroid
    float centroid_radius = 0.0f;   // normalised radius of the mask centroid from the principal point
    float ego_lin_mps = 0.0f;
    float ego_ang_radps = 0.0f;
};

struct Vars { float pos = 0.0f, size = 0.0f, yaw = 0.0f; };   // m², m², rad²

// Robust image-plane speed at the object (m/s). Producer-independent: the ego branch carries it when motion_dotd is absent.
inline float magnitude(const MotionView& v, const Gains& g)
{
    return std::max(std::abs(v.motion_dotd), v.ego_lin_mps + g.ang_lever_m * v.ego_ang_radps);
}

// Off-axis factor ∈ [0, 1]: (r / ref)², reaching 1 at the reference radius. Continuous in r (no cut-off anywhere).
inline float periphery(float centroid_radius, const Gains& g)
{
    const float ref = std::max(1e-6f, g.periph_ref);
    const float r = std::max(0.0f, centroid_radius) / ref;
    return std::clamp(r * r, 0.0f, 1.0f);
}

// The fresh (ρ = 0) ego-motion common-mode variances of one camera frame. The arithmetic is the fitter's, unchanged.
inline Vars common_mode_vars(const MotionView& v, const Gains& g)
{
    const float mag = magnitude(v, g);
    const float per = periphery(v.centroid_radius, g);
    return {std::pow(g.pos * mag, 2.0f) * per, std::pow(g.size * mag, 2.0f) * per, std::pow(g.yaw * mag, 2.0f) * per};
}

// The share of a frame's position information the motion common-mode leaves, relative to the same frame taken still.
// A frame of N points whose shared error has variance s (the camera's static boundary error) carries, as N grows, position
// information 1/s; adding the fresh motion variance m makes it 1/(s + m). The ratio s/(s + m) ∈ (0, 1]: exactly 1 when m = 0,
// never exactly 0 for a finite speed, and smooth in radius and speed. s ≤ 0 (no static shared error staged) ⇒ the ratio is
// undefined; return 1 when m = 0 and 0 otherwise (the limit s → 0⁺), a degenerate-input guard, not a threshold.
inline float frame_information_fraction(float static_var, float motion_var)
{
    const float m = std::max(0.0f, motion_var);
    if (not (static_var > 0.0f)) return m > 0.0f ? 0.0f : 1.0f;
    return static_var / (static_var + m);
}

}   // namespace rc::motion_cm
