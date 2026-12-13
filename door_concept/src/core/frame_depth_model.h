// frame_depth_model.h — THE LEAF-DEPTH CHANNEL's likelihood (existence ledger channel `fd`, 2026-12-12, door_22; rebuilt after review I2).
//
// ★WHY. Every other existence channel asks what a door LOOKS like, and a door-shaped thing answers all of them. The door model predicts
//  more than an outline: a doorway is a HOLE in the wall — a shut leaf sits somewhere in the reveal, an open one shows the space beyond —
//  and a door-shaped OBJECT stands in front of the wall instead. The ZED's depth tests that.
//
// ★THE MEASUREMENT (door_frame_evidence.h frame_depth_steps): at each visible edge sample of the predicted frame, the step
//  x = d_hole − d_wall − Δ_plane (m). Relative: the common-mode bias cancels. Positive = the hole side is FARTHER.
//
// ★THE MODEL — physical; ONE measured density. f = the step's read noise on blank wall (fitted: Gaussian core + Cauchy tail,
//  tools/fit_frame_depth.py, frame_depth_fitted.h). Every hypothesis is f shifted by what stands at the hole:
//    N  no door (wall):      x ~ f(x)
//    D  a SHUT door:         x ~ f(x − s), s ~ U[−c, W] what the frame's hole side shows, ONE s for the whole frame: the leaf anywhere from
//                            flush with the far face (W = Existence.WallThicknessM) to a casing standing PROUD of this one (c =
//                            DoorConcept.FrameCasingM; review I2: "recess plus a proud casing"). A flush door (s ≈ 0) reads like wall: depth
//                            cannot tell them apart, and the frame term says so — it tends to 0 as the frame grows (−ln of the prior's width
//                            over the noise, once per frame, not per sample) instead of refuting it (the two-face histogram: −2.75/sample).
//    D  an OPEN door:        x_i ~ ∫ f(x_i − h) dh / D, h ~ U(0, D] per sample (the room beyond is at many depths)
//    K  a door-shaped OBJECT in front of the wall: x ~ f(x + e), e ~ U[0, E] its front's standoff, one e for the frame, E = the door's own
//                            width (an object deeper than that blocks the swing of the door it imitates: it is not in the doorway, it is
//                            in front of it).
//  The frame's terms are per-sample means of the log ratios against N, each marginal over the frame's shared s / e:
//    T_D = (1/Σw) ln[(1 − P_open) ⟨Π f(x_i − s)/f(x_i)⟩_s + P_open Π p_open(x_i)/f(x_i)],   T_K = (1/Σw) ln ⟨Π f(x_i + e)/f(x_i)⟩_e
//  (Π with the samples' weights as exponents.) T_D goes to Sc, T_K to Sk (place_belief.h): depth separates a door from a look-alike.
//  ★ONE TRIAL PER VIEW, as every ledger channel. ★OCCLUSION: another WALL takes the sample's weight (it holds); a masked object and the
//  door's own leaf are mixture components (frame_depth_frame_term), so the depth itself says whether they stood in front.
// Header-only, DSR-free.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <vector>
#include "frame_depth_fitted.h"
#include "../door_frame_evidence.h"

namespace rc::door::core
{
/// ★THE READ NOISE f, SPLIT (2026-12-12). f = π N(x; μ, σ²) + (1 − π) Cauchy(x; μ, γ) (fitted on blank wall). The CORE is the read of the
///  surface: under a hypothesis that puts the hole's surface at `shift` it moves there. The TAIL is the reads that are not of that surface
///  (mixed and flying pixels at the jamb, the window catching the casing or the floor): it stays where the edge is, whatever stands in the
///  hole. (A tail that moved with the hypothesis would let a gross read 0.5 m in front of the wall "favour" whichever hypothesis shifts
///  the Cauchy's centre toward it — a heavy tail's ratio, not evidence.)
[[nodiscard]] inline double frame_depth_core_pdf(double x)
{
    using namespace fitted;
    const double z = (x - kFrameDepthNoiseMu) / kFrameDepthNoiseSigma;
    return std::exp(-0.5 * z * z) / (kFrameDepthNoiseSigma * std::sqrt(2.0 * std::numbers::pi));
}
[[nodiscard]] inline double frame_depth_core_cdf(double x)
{
    using namespace fitted;
    return 0.5 * std::erfc(-(x - kFrameDepthNoiseMu) / (kFrameDepthNoiseSigma * std::numbers::sqrt2));
}
[[nodiscard]] inline double frame_depth_tail_pdf(double x)
{
    using namespace fitted;
    const double c = (x - kFrameDepthNoiseMu) / kFrameDepthNoiseGamma;
    return 1.0 / (std::numbers::pi * kFrameDepthNoiseGamma * (1.0 + c * c));
}
/// The read of a surface at `shift` behind the wall face (negative = in front), with the fixed tail. shift = 0 is f itself.
[[nodiscard]] inline double frame_depth_noise_pdf(double x, double shift = 0.0)
{
    return fitted::kFrameDepthNoisePi * frame_depth_core_pdf(x - shift) + (1.0 - fitted::kFrameDepthNoisePi) * frame_depth_tail_pdf(x);
}
/// A surface anywhere in [lo, hi] (one per sample), with the fixed tail.
[[nodiscard]] inline double frame_depth_spread_pdf(double x, double lo, double hi)
{
    const double core = std::max(0.0, frame_depth_core_cdf(x - lo) - frame_depth_core_cdf(x - hi)) / std::max(hi - lo, 1e-6);
    return fitted::kFrameDepthNoisePi * core + (1.0 - fitted::kFrameDepthNoisePi) * frame_depth_tail_pdf(x);
}
/// An open doorway at one sample: a hole of depth h ~ U(0, D], D the deepest return recorded.
[[nodiscard]] inline double frame_depth_open_pdf(double x) { return frame_depth_spread_pdf(x, 0.0, fitted::kFrameDepthBeyondM); }
/// Something NEARER than the wall at the HOLE-side read: h ~ U[−R, 0] (R the sample's range). What the door's own leaf swung toward the
/// camera predicts.
[[nodiscard]] inline double frame_depth_near_pdf(double x, double range_m) { return frame_depth_spread_pdf(x, -std::max(range_m, 1e-2), 0.0); }
/// A masked object standing in front of EITHER read: at the hole side the step reads nearer, at the wall side farther (the wall side is
/// what it hides): x ~ U[−R, R]. What a ZED non-door mask at the sample predicts.
[[nodiscard]] inline double frame_depth_occluder_pdf(double x, double range_m)
{
    const double R = std::max(range_m, 1e-2);
    return frame_depth_spread_pdf(x, -R, R);
}

/// ∫_lo^hi e^{g(s)} ds / (hi − lo) in the log domain for a frame's log ratio g (sharply peaked: its width shrinks as 1/√n), by the midpoint
/// rule on a coarse grid whose best cell and neighbours are re-integrated on a fine one — a QUADRATURE resolution, not a model constant.
template <class G>
[[nodiscard]] inline double frame_depth_log_mean(G&& g, double lo, double hi)
{
    constexpr int kCoarse = 64, kFine = 64;
    const double hc = (hi - lo) / kCoarse;
    std::array<double, kCoarse> c{};
    for (int k = 0; k < kCoarse; ++k) c[k] = g(lo + (k + 0.5) * hc);
    const int kb = int(std::ranges::max_element(c) - c.begin());
    const int k0 = std::max(0, kb - 1), k1 = std::min(kCoarse - 1, kb + 1);
    std::vector<double> terms;   // each: the log of one cell's mass
    for (int k = 0; k < kCoarse; ++k)
        if (k < k0 or k > k1) terms.push_back(c[k] + std::log(hc));
    const double a = lo + k0 * hc, hf = (k1 - k0 + 1) * hc / kFine;
    for (int j = 0; j < kFine; ++j) terms.push_back(g(a + (j + 0.5) * hf) + std::log(hf));
    const double mx = *std::ranges::max_element(terms);
    double acc = 0.0;
    for (const double t : terms) acc += std::exp(t - mx);
    return mx + std::log(acc) - std::log(hi - lo);
}

/// One frame's terms against "no door": the door's (shut or open, P_open) and the look-alike's; and the measured weight.
struct FrameDepthTerm { double l = 0.0; double lk = 0.0; double w = 0.0; int n = 0; };

/// ★OCCLUSION IS A MIXTURE, AND DEPTH-AWARE (review I3). A read the ZED masks as a non-door object (step.rho) may be that object standing
///  in front of one of the two reads (frame_depth_occluder_pdf) or not (the object is on the wall, or the mask spills: the read is the hole's or the
///  wall's). The same mixture enters every hypothesis, so a nearer read under a mask is no evidence for or against a door, a read at the
///  wall or in the recess still is, and a look-alike — which IS the masked object, standing at its own standoff e — keeps what separates
///  it. The door's own leaf swung toward the camera (step.leaf_front) is the open branch's nearer component, not a weight.
[[nodiscard]] inline FrameDepthTerm frame_depth_frame_term(std::span<const rc::door::DepthStep> steps, float p_open, float wall_thickness_m,
                                                           float casing_m, float lookalike_depth_m)
{
    FrameDepthTerm t;
    struct S { double x, w, rho, g, l0; };   // g: the masked occluder's density at the read
    std::vector<S> ss;
    double open = 0.0;
    for (const auto& s : steps)
    {
        if (not (s.w > 0.0f) or not std::isfinite(s.x)) continue;
        const double x = s.x, w = s.w, rho = std::clamp(double(s.rho), 0.0, 1.0), lf = std::clamp(double(s.leaf_front), 0.0, 1.0);   // clamp: probabilities
        const double g = frame_depth_occluder_pdf(x, s.range_m);
        const double l0 = std::log((1.0 - rho) * frame_depth_noise_pdf(x) + rho * g);
        open += w * (std::log((1.0 - rho) * ((1.0 - lf) * frame_depth_open_pdf(x) + lf * frame_depth_near_pdf(x, s.range_m)) + rho * g) - l0);
        ss.push_back({x, w, rho, g, l0});
        t.w += w;
        ++t.n;
    }
    if (not (t.w > 0.0)) return t;
    // the frame's log ratio for ONE surface at `shift` behind the face (a shut leaf or a casing: shift in [−c, W]; a look-alike's front: [−E, 0])
    const auto frame_at = [&](double shift)
    {
        double acc = 0.0;
        for (const auto& q : ss) acc += q.w * (std::log((1.0 - q.rho) * frame_depth_noise_pdf(q.x, shift) + q.rho * q.g) - q.l0);
        return acc;
    };
    const double shut = frame_depth_log_mean(frame_at, -double(casing_m), double(wall_thickness_m));
    const double look = frame_depth_log_mean(frame_at, -double(lookalike_depth_m), 0.0);
    const double po = std::clamp(double(p_open), 0.0, 1.0);   // clamp: a probability
    const double a = po < 1.0 ? std::log1p(-po) + shut : -std::numeric_limits<double>::infinity();
    const double b = po > 0.0 ? std::log(po) + open : -std::numeric_limits<double>::infinity();
    const double hi = std::max(a, b), lo = std::min(a, b);
    t.l = (hi + std::log1p(std::exp(lo - hi))) / t.w;
    t.lk = look / t.w;
    return t;
}

/// P(the leaf is open NOW): the leaf posterior p_fit, last informed `dt_s` ago, survives with e^{−h dt} (h the leaf channel's move hazard,
/// door_identity_table.h kLeafRestoreHazardPerS); a leaf moved since is anywhere in [0, φmax], whose open share under leaf_p_open's own
/// weight (1 − cos φ) is 1 − sin(φmax)/φmax. dt unknown (NaN) ⇒ p_fit as it is.
[[nodiscard]] inline double leaf_p_open_aged(double p_fit, double dt_s, double hazard_per_s, double phi_max_rad)
{
    if (not std::isfinite(dt_s)) return p_fit;
    const double surv = std::exp(-hazard_per_s * std::max(0.0, dt_s));
    const double moved = phi_max_rad > 0.0 ? 1.0 - std::sin(phi_max_rad) / phi_max_rad : 0.0;
    return surv * p_fit + (1.0 - surv) * moved;
}
}  // namespace rc::door::core
