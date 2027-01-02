// view_ledger.h — Per-viewpoint existence evidence ledger, shared by all evidence channels.
// All frames of a view form one trial: recompute(v) replaces the view's previous LLR (never adds).
// Header-only, DSR-free.
//
// Absorption rule: score against existing views of the same visit with
//   k = exp(-1/2 [ (db/alpha)^2 + (dr/R_eff)^2 ]),  R_eff = hypot(R, spread_m),  alpha = atan(R_eff / d).
// Assign to best view if k >= 0.5, else open a new view (views of different visits never merge).
// Domain: R > 0 and s2 > 0 required; invalid inputs are no-ops contributing 0 (never NaN).
// add_* leave a view's LLR stale until recompute(v). Actuation accumulates (+=); all other channels
// are aggregates replaced on recompute.
// Keys are door-relative (range, bearing from door_normal) and invariant under room-frame transforms.
//
// Serialisation (single line, classic locale, std::from_chars, space-separated):
//   "VL{1..6} <nviews>" followed by per-view records (key, actuation, llr, Zed/Ricoh BernoulliAgg,
//   geo, support [VL2+], support sum_q [VL3+], framed geo [VL4/VL5/VL6], lidar [VL5]);
//   optional trailing "FD"/"FD2 <nviews>" (leaf-depth) and "CV1"/"CV2 <nviews>" (raw detector sums).
#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <numbers>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
#include <Eigen/Dense>
#include "detector_llr.h"

namespace rc::door::core
{
using Vec2f = Eigen::Vector2f;
enum class Channel : std::uint8_t { Zed, Ricoh, Geometry, Actuation, Support };

struct ViewKey { float bearing = 0.f; float range = 0.f; int visit = 0; };   // door-relative

/// Per-view Bernoulli aggregate over its frames: sums of q, hit weight (association weight of a hit, 0 for a miss) and the
/// per-frame effective false-alarm rate f_eff (false_alarm_eff). hit_c = ln(hit_rate/false_alarm) of the camera's model.
struct BernoulliAgg
{
    double n = 0, sum_q = 0, sum_hit_w = 0, sum_f = 0; float hit_c = 0.f;   // effective sums (raw combined with cover)
    // Raw sums before modelled-object cover (o, c) so apply_cover() can re-derive effective sums
    // whenever scene claims change; raw = false keeps stored effective sums directly.
    double raw_q = 0, raw_f = 0; float raw_hit_c = 0.f, cam_z = 0.f, o = 0.f, c = 0.f; bool raw = false;
    // Per-frame image confusion sums (Σci, Σci*q, Σci*f) for exact effective() recomputation.
    double raw_ci = 0, raw_ciq = 0, raw_cif = 0;
};
struct GaussAgg
{
    double n = 0, sum_x = 0, sum_w = 0; float mu0 = 0, mu1 = 0, s2 = 1;
    // One-model geometry (add_geometry_t): each frame is scored with ITS OWN controls and the view keeps the sum of those terms
    // (w_i * l_i), so no frame overwrites another and no later frame re-prices an earlier one. mu0/mu1/s2 are unused then.
    bool framed = false; double sum_lg = 0;
};
/// The Student-t frame term (add_geometry_t): l = −(ν+1)/2 [ln(1 + z1²/ν) − ln(1 + z0²/ν)], z0 = (x − mu0)/s, z1 = z0 − mu1_sd, ν = k − 1.
/// Bounded in x (|l| ≤ sup_z |l|, finite for every finite ν): s is ESTIMATED from the frame's k control contours, so a frame cannot carry
/// the unbounded evidence a Gaussian of known s would give it. 0 for mu1_sd = 0 ("no information") or a non-finite result.
[[nodiscard]] inline double geometry_t_term(double x, double mu0, double s2, double mu1_sd, double nu)
{
    if (not (mu1_sd > 0.0 and nu > 0.0 and s2 > 0.0)) return 0.0;
    const double z0 = (x - mu0) / std::sqrt(s2), z1 = z0 - mu1_sd;
    const double l = -0.5 * (nu + 1.0) * (std::log1p(z1 * z1 / nu) - std::log1p(z0 * z0 / nu));
    return std::isfinite(l) ? l : 0.0;
}
/// Rescores a legacy (unframed) geometry aggregate as one Cauchy frame (k = 2 controls, ν = 1)
/// weighted by mean weight, clamped >= 0 when geometry_may_refute is false. Returns sum (term * n).
[[nodiscard]] inline double rescored_legacy_geometry(const GaussAgg& g, std::optional<float> mu1_sd, bool geometry_may_refute)
{
    if (not (g.n > 0 and g.sum_w > 0 and g.s2 > 0.f)) return 0.0;
    const double s = std::sqrt(double(g.s2));
    const double d = mu1_sd.has_value() ? double(*mu1_sd) : (double(g.mu1) - g.mu0) / s;
    const double xb = g.sum_x / g.sum_w, wb = g.sum_w / g.n;
    double lg = wb * geometry_t_term(xb, g.mu0, g.s2, d, 1.0);
    if (not geometry_may_refute) lg = std::max(0.0, lg);
    return std::isfinite(lg) ? lg * g.n : 0.0;
}
/// The fit-support channel's per-view aggregate: the weighted mean of x over the view's frames, scored once (support_llr); the
/// model it was scored with travels with it (as geo's mu0/mu1/s2 do), so a restored ledger recomputes without the table.
struct SupportAgg { double n = 0, sum_x = 0, sum_w = 0, sum_q = 0; SupportModel m; };
/// The LiDAR opening channel's per-view aggregate (one-model): the mean over the view's sweeps of each sweep's opening_view_llr (door_opening_edges.h:
/// the sweep's mean per-bin log ratio over the aperture span, weighted by the line of sight to it). One sweep is one trial; the view's term is their mean.
struct LidarAgg { double n = 0, sum = 0; };
/// The leaf-depth channel's per-view aggregate (frame_depth_model.h): the sum of the frames' weighted terms w_f·ℓ_f. Each frame is
/// scored with ITS OWN P(open) and visibility when it arrives (no later frame re-prices it); the view's term is sum / n, one trial per view.
/// sum_k: the same frames under a LOOK-ALIKE (frame_depth_model.h T_K), which lookalike_sum puts where the door's term was.
struct DepthAgg { double n = 0, sum = 0, sum_k = 0; };

/// Shared per-view detection-rate Beta-Binomial model: all frames of one view share a detection
/// rate θ ~ Beta(κ*m, κ*(1-m)), with m = (u*μ) ⊕ f (u = 1 for door D, u ~ U(0, 1] for look-alike K).
/// ⚑ Model constants fitted on one world's real doors; re-measure on a second world.
inline constexpr double kViewRateConcentration = 11.2;   // κ
inline constexpr double kViewHitScale = 0.80;            // c
/// Probability a detector is completely blind to a door from a given viewpoint (caps miss LLR at ln π0).
/// ⚑ Same source as κ and c: one world's real doors.
inline constexpr double kViewBlindProb = 1.0 / 74.0;     // π0
/// Probability a camera is blind to a door from all viewpoints (caps per-camera silence at ln π_b).
/// ⚑ Re-measure on a second world.
inline constexpr double kCameraBlindProb = 1.0 / 7.0;    // π_b
/// Place-level door rate scale prior: s ~ LogNormal(0, σ_s). σ_s = ln 2: "a door's rate is known to
/// within a factor of two". ⚑ Generic constant, not fitted.
inline constexpr double kDoorRateScaleSigma = 0.40546510810816438;   // σ_s = ln 1.5
/// Per-view log-marginals {d, n} under door D (at multiplier u) and nothing N (persistent reporter
/// shares the same multiplier u so D's rate scale cannot out-explain N under an image cause).
struct ViewLL { double d = 0.0, n = 0.0; };
[[nodiscard]] inline ViewLL view_bern_ll(double n, double q_bar, double f_bar, double k, double u = 1.0)
{
    if (not (n > 0.0 and q_bar > 0.0)) return {};
    k = std::clamp(k, 0.0, n);
    // Extract door's own rate r from q_bar = r ⊕ f_bar so confusion in f_bar is not double-counted under D.
    const double fb = std::clamp(f_bar, 0.0, 1.0 - 1e-9);                                   // clamp: a probability
    const double mu = std::clamp(kViewHitScale * (q_bar - fb) / (1.0 - fb), 0.0, 1.0);    // clamp: a probability
    const double f = std::clamp(kViewHitScale * fb, 1e-12, 1.0 - 1e-9);                    // clamp: a probability (and ln f finite)
    const double r = std::clamp(u * mu, 0.0, 1.0);
    const double m = std::clamp(r + f - r * f, 1e-12, 1.0 - 1e-9);
    const double a = kViewRateConcentration * m, b = kViewRateConcentration * (1.0 - m);
    const auto lbeta = [](double x, double y) { return std::lgamma(x) + std::lgamma(y) - std::lgamma(x + y); };
    // Geometric interpolation between floor(k) and ceil(k) for fractional association weights
    // (avoids analytic continuation of Beta at tiny a = κ*f over-crediting 0.01-weight stray hits).
    const double k0 = std::floor(k), t = k - k0, k1 = std::min(n, k0 + 1.0);
    const auto ln_seq = [&](double aa, double bb)
    {
        const double l0 = lbeta(k0 + aa, n - k0 + bb) - lbeta(aa, bb);
        if (not (t > 0.0)) return l0;
        const double l1 = lbeta(k1 + aa, n - k1 + bb) - lbeta(aa, bb);
        return (1.0 - t) * l0 + t * l1;
    };
    const double ln_d = ln_seq(a, b);
    // N: false alarms of one view share one rate θ_N ~ Beta(κ*f, κ*(1-f)) (⚑ same κ assumed for both
    // sources), mixed with a persistent door-like reporter of probability ρ = f_bar / q_bar so a
    // view's positive evidence is bounded by -ln ρ = ln(hr/fa) regardless of frame count.
    const double an = kViewRateConcentration * f, bn = kViewRateConcentration * (1.0 - f);
    const double rho = std::clamp(fb / q_bar, 0.0, 1.0);   // clamp: a probability (f̄ <= q̄ by construction)
    const double m1 = m;   // the reporter at the door's rate, at this multiplier
    const double ln_rep = ln_seq(kViewRateConcentration * m1, kViewRateConcentration * (1.0 - m1));
    double ln_n = ln_rep;
    if (rho < 1.0)
    {
        const double x = std::log1p(-rho) + ln_seq(an, bn), y = rho > 0.0 ? std::log(rho) + ln_rep : -std::numeric_limits<double>::infinity();
        const double mm = std::max(x, y);
        ln_n = mm + std::log(std::exp(x - mm) + std::exp(y - mm));
    }
    return {ln_d, ln_n};
}
[[nodiscard]] inline double view_bern_llr(double n, double q_bar, double f_bar, double k, double u = 1.0)
{
    const ViewLL v = view_bern_ll(n, q_bar, f_bar, k, u);
    // the blind view (kViewBlindProb): with π0 the view's frames are N's, ratio 1 — ln[π0 + (1 − π0) e^ℓ], in the log domain
    // (written so that ℓ = 0, D and N alike, returns exactly 0, and neither branch overflows)
    const double l = v.d - v.n;
    return l >= 0.0 ? l + std::log1p(kViewBlindProb * std::expm1(-l)) : std::log1p((1.0 - kViewBlindProb) * std::expm1(l));
}
struct View
{
    ViewKey key; 
    std::array<BernoulliAgg, 2> bern;   // Zed, Ricoh
    LidarAgg lid;
    DepthAgg fd;
    GaussAgg geo; SupportAgg sup; float actuation_llr = 0; float llr = 0;
    float llr_percept = 0;   // the perceptual part of llr (recomputed with it; llr - llr_percept = the physical part)
    float llr_det = 0;       // the detector channels' part of llr_percept (recomputed with it; not persisted)
    float llr_holes = 0;     // the hole tests' part (LiDAR opening, leaf depth): what a look-alike does not pass (recomputed; not persisted)
    float llr_rate = 0;      // view-rate model: the channels that count misses, at the door's nominal rate scale s = 1 (recomputed; not persisted)
};

class ViewLedger
{
public:
    /// Locate (or open) the view for a frame taken from cam_xy of the door at door_xy; returns its index.
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);

    std::size_t observe(const Vec2f& cam_xy, const Vec2f& door_xy, const Vec2f& door_normal, float R, float spread_m, int visit)
    {
        if (not (R > 0.f) or not std::isfinite(R) or not std::isfinite(spread_m)) return npos;
        const auto [best, bearing, range] = locate(cam_xy, door_xy, door_normal, R, spread_m, visit);
        if (best != npos) return best;
        View v; v.key = {bearing, range, visit};
        views_.push_back(v);
        ++version_;
        return views_.size() - 1;
    }
    /// The view a frame WOULD join (npos: none yet), without opening one: the ricoh's missed frames are logged against it, not observed.
    [[nodiscard]] std::size_t find_view(const Vec2f& cam_xy, const Vec2f& door_xy, const Vec2f& door_normal, float R, float spread_m, int visit) const
    {
        if (not (R > 0.f) or not std::isfinite(R) or not std::isfinite(spread_m)) return npos;
        return std::get<0>(locate(cam_xy, door_xy, door_normal, R, spread_m, visit));
    }
    /// One frame of a camera channel (Zed or Ricoh): q = detect_prob, m = that camera's model (f_eff and the hit constant are
    /// derived here), hit_w = association weight of a hit (0 for a miss frame).
    /// `confusion` (object_confusion.h): c, the rate at which modelled objects on the sightlines report a door at the place (q is then
    /// already the door's VISIBLE share). Both hypotheses gain that cause: the frame enters as P(report | D) = q ⊕ c, P(report | N) = f ⊕ c,
    /// so the hit constant is ln[(q ⊕ c) / (f ⊕ c)] and the miss ln[(1 − q)/(1 − f)] (c cancels in miss_llr of the two). c = 0: the old
    /// arithmetic exactly (that branch is untouched). The aggregates and the string format are unchanged.
    /// One frame of a camera channel. q = the door's own P(report) from this frame (no modelled object in it), cam_z = the camera's height
    /// (room frame) for the view's cover (apply_cover). The effective sums carry the view's current cover.
    void add_bernoulli(std::size_t v, Channel c, float q, const DetectorModel& m, float hit_w, float cam_z = 0.f, float ci = 0.f)
    {
        if (v >= views_.size()) return;
        if (c == Channel::Ricoh and not (hit_w > 0.f) and not ricoh_counts_misses) return;   // Ricoh is hits-only when ricoh_counts_misses is false
        ++version_;
        auto& a = views_[v].bern[c == Channel::Ricoh ? 1 : 0];
        if (not a.raw and a.n > 0) { a.raw_q = a.sum_q; a.raw_f = a.sum_f; a.raw_hit_c = a.hit_c; }   // a pre-raw ledger: its sums become the raw base
        a.raw = true;
        const float fe = false_alarm_eff(m, q), cim = std::isfinite(ci) ? std::clamp(ci, 0.f, 1.f) : 0.f;   // clamp: a probability
        a.n += 1; a.sum_hit_w += hit_w; a.raw_q += q; a.raw_f += fe;
        a.raw_ci += cim; a.raw_ciq += double(cim) * q; a.raw_cif += double(cim) * fe;
        if (q > 0.f) a.raw_hit_c = hit_llr(q, m, 1.f);
        if (std::isfinite(cam_z)) a.cam_z = cam_z;
        effective(a);
    }
    /// Re-derive effective sums for every view against current scene object cover `cover_of(cam) -> {o, c}`
    /// and recompute any view whose cover changed.
    template <class CoverFn>
    void apply_cover(const Vec2f& door_xy, const Vec2f& door_normal, bool geometry_may_refute, CoverFn&& cover_of)
    {
        const Vec2f perp(-door_normal.y(), door_normal.x());
        for (std::size_t i = 0; i < views_.size(); ++i)
        {
            bool changed = false;
            for (auto& a : views_[i].bern)
            {
                if (not a.raw or a.n <= 0) continue;
                const Vec2f d = views_[i].key.range * (std::cos(views_[i].key.bearing) * door_normal + std::sin(views_[i].key.bearing) * perp);
                const auto [o, c] = cover_of(Eigen::Vector3d(door_xy.x() + d.x(), door_xy.y() + d.y(), a.cam_z));
                const float oo = std::isfinite(o) ? std::clamp(o, 0.f, 1.f) : 0.f, cc = std::isfinite(c) ? std::clamp(c, 0.f, 1.f) : 0.f;   // clamp: probabilities
                if (oo != a.o or cc != a.c) { a.o = oo; a.c = cc; effective(a); changed = true; }
            }
            if (changed) recompute(i, geometry_may_refute);
        }
    }
    /// One geometry frame, one-model form. x = the leaf contour's edge support, mu0/s2 = the mean and variance of the k control
    /// contours of THIS frame, present = mu0 + mu1_sd * s. Each hypothesis is scored with a Student-t of k - 1 degrees of freedom
    /// (s is itself estimated from k contours, so a 2-control s is not exact): l = -(nu+1)/2 [ln(1+z1^2/nu) - ln(1+z0^2/nu)],
    /// z = (x - mu) / s. The view's term is sum(w_i l_i) / n: the weight-averaged mean of its frames' terms. mu1_sd = 0 (a fitted
    /// "this channel carries no information") gives exactly 0. Two-sided: a refutation is as much evidence as a confirmation.
    void add_geometry_t(std::size_t v, float x, float w, float mu0, float s2, float mu1_sd, int k, bool may_refute = true)
    {
        if (v >= views_.size() or not (s2 > 0.f) or not (w >= 0.f)) return;
        ++version_;
        auto& g = views_[v].geo;
        if (not g.framed)
        {   // a view that held an old-style aggregate: re-scored under the CURRENT geometry model (rescored_legacy_geometry), never with the mu1 = mu0 + 2 s it was written under
            g.sum_lg = rescored_legacy_geometry(g, std::optional<float>(mu1_sd), may_refute);
            g.framed = true;
        }
        const double l = k >= 2 ? geometry_t_term(x, mu0, s2, mu1_sd, double(k - 1)) : 0.0;
        g.n += 1; g.sum_x += double(w) * x; g.sum_w += w; g.sum_lg += double(w) * l;
    }
    /// One geometry frame: statistic x with weight w; hypotheses N(mu0,s2) (absent) vs N(mu1,s2) (present).
    void add_geometry(std::size_t v, float x, float w, float mu0, float mu1, float s2)
    {
        if (v >= views_.size() or not (s2 > 0.f)) return;
        ++version_;
        auto& g = views_[v].geo;
        g.n += 1; g.sum_x += double(w) * x; g.sum_w += w; g.mu0 = mu0; g.mu1 = mu1; g.s2 = s2;
    }
    /// One frame of fit support: clutter share x, weight w (pose overlap κ), and q = P(scored window
    /// lies on the opening) (door_opening_edges.h). Support LLR is mixed as log((1 - q) + q*exp(l)).
    void add_support(std::size_t v, float x, float w, const SupportModel& m, float q = 1.f)
    {
        if (v >= views_.size()) return;
        ++version_;
        auto& s = views_[v].sup;
        s.n += 1; s.sum_x += double(w) * x; s.sum_w += w; s.sum_q += std::clamp(std::isfinite(q) ? q : 0.f, 0.f, 1.f); s.m = m;   // clamp: domain of a probability
    }
    /// One sweep's opening term (opening_view_llr). Not finite = no term (a sweep that saw nothing of the span adds nothing, it is not a zero trial).
    void add_lidar(std::size_t v, float llr)
    {
        if (v >= views_.size() or not std::isfinite(llr)) return;
        ++version_;
        views_[v].lid.n += 1; views_[v].lid.sum += llr;
    }
    /// One frame of the leaf-depth channel: its term l (frame_depth_frame_term) and weight w (the visible share of the frame × κ).
    /// Not finite = no term.
    void add_frame_depth(std::size_t v, float l, float w, float lk = 0.0f)
    {
        if (v >= views_.size() or not std::isfinite(l) or not std::isfinite(w) or not std::isfinite(lk) or not (w >= 0.0f)) return;
        ++version_;
        views_[v].fd.n += 1; views_[v].fd.sum += double(w) * l; views_[v].fd.sum_k += double(w) * lk;
    }
    /// The leaf-depth channel under a look-alike, summed over the views (one trial per view, as the door's term).
    [[nodiscard]] double depth_lookalike_shift() const
    {
        double s = 0.0;
        for (const auto& v : views_) if (v.fd.n > 0) s += (v.fd.sum_k - v.fd.sum) / v.fd.n;
        return s;
    }
    void add_actuation(std::size_t v, float llr) { if (v < views_.size()) { views_[v].actuation_llr += llr; ++version_; } }

    /// Recompute view v's llr from its aggregate (replacing the old one). Returns the CHANGE in sum().
    float recompute(std::size_t v, bool geometry_may_refute)
    {
        if (v >= views_.size()) return 0.f;
        View& w = views_[v];
        ++version_;
        float l = 0.f;                          // the perceptual channels; actuation joins it at the end, kept apart (place_belief.h)
        float rate = 0.f;                       // (the view-rate channels' part of it, at s = 1: door_rate_sum replaces it by the place's integral over s)
        for (std::size_t i = 0; i < w.bern.size(); ++i)
        {
            const auto& a = w.bern[i];
            if (a.n <= 0) continue;
            // When beta_hit_fraction is true, shrink mean frame term by n/(n + 1) (one neutral pseudo-frame).
            const float qb = float(a.sum_q / a.n), fb = float(a.sum_f / a.n), db = float(a.sum_hit_w / a.n);
            const double sh = beta_hit_fraction ? a.n / (a.n + 1.0) : 1.0;
            if (view_rate_model and (i == 0 or ricoh_counts_misses))
            {   // Shared per-view detection rate (look-alike counterpart integrated across place in lookalike_sum).
                const float lr = float(sh * view_bern_llr(a.n, a.sum_q / a.n, double(fb), a.sum_hit_w));
                l += lr;
                rate += lr;
                continue;
            }
            // One trial at the view's mean frame (or hits-only Ricoh).
            const float hit = qb > 0.f ? a.hit_c : 0.f;
            float lc = db > 0.f ? db * hit : 0.f;   // a zero weight never multiplies an llr (0 * -inf = NaN)
            if (not view_rate_model and (i == 0 or ricoh_counts_misses) and db < 1.f) lc += (1.f - db) * miss_llr(qb, fb);   // the ZED alone counts misses: the ricoh contributes hits only (a persisted VL1/VL2 ricoh aggregate keeps only its hit part too)
            lc *= float(sh);
            l += lc;
        }
        const float l_det = l;
        if (w.lid.n > 0) l += float(w.lid.sum / w.lid.n);   // the LiDAR opening: the mean of the view's sweeps, one trial per view
        if (w.fd.n > 0) l += float(w.fd.sum / w.fd.n);      // the leaf depth: the mean of the view's frames' weighted terms, one trial per view
        const float l_phys = l - l_det;   // LiDAR opening + leaf depth: tests of a HOLE, which a look-alike does not pass (0 under K against N)
        const auto& g = w.geo;
        if (g.framed)
        {   // geometry_one_sided: the legacy (flag-off) channel with GeometryMayRefute false can only push L up — on the VIEW's term, as before
            if (g.n > 0) l += geometry_one_sided ? std::max(0.f, float(g.sum_lg / g.n)) : float(g.sum_lg / g.n);
        }
        else if (g.sum_w > 0 and g.n > 0 and g.s2 > 0.f)
        {
            const float xb = float(g.sum_x / g.sum_w), wb = float(g.sum_w / g.n);
            float lg = wb * ((xb - g.mu0) * (xb - g.mu0) - (xb - g.mu1) * (xb - g.mu1)) / (2.f * g.s2);
            if (not geometry_may_refute) lg = std::max(0.f, lg);
            l += lg;
        }
        if (const auto& s = w.sup; s.n > 0 and s.sum_w > 0)
        {   // ONE ℓ per view: the mean x, weighted, scored once — then marginalised over whether the window was on the opening
            const double ls = double(s.sum_w / s.n) * double(support_llr(float(s.sum_x / s.sum_w), s.m));
            const double q = std::clamp(s.sum_q / s.n, 0.0, 1.0);
            if (q >= 1.0) l += float(ls);
            else if (q > 0.0)
            {
                const double a = std::log1p(-q), b = std::log(q) + ls, mx = std::max(a, b);
                l += float(mx + std::log(std::exp(a - mx) + std::exp(b - mx)));
            }
        }
        w.llr_percept = l;
        w.llr_det = l_det;
        w.llr_holes = l_phys;
        w.llr_rate = rate;
        l += w.actuation_llr;
        const float change = l - w.llr;
        w.llr = l;
        return change;
    }

    /// One-model: the ricoh counts misses (a frame of q > 0 with no detection is a trial) with its own fitted model, like the ZED.
    /// Set by the owner from cfg.exist_one_model; also passed through parse(). False = today's hits-only ricoh.
    bool ricoh_counts_misses = false;
    /// Existence.ViewRateModel: score miss-counting channels via view_bern_llr and place-level lookalike_sum.
    bool view_rate_model = false;
    bool beta_hit_fraction = false;   // one-model: shrink mean frame term by n/(n + 1) (not persisted)
    /// Clamp framed geometry view terms >= 0 when GeometryMayRefute is false (flag-off mode).
    bool geometry_one_sided = false;

    /// Set model flags and recompute every view whenever any flag changes (⚠ call before remember()
    /// and at the top of every update so view sums stay consistent with the active model).
    void configure(bool ricoh_counts, bool beta_hit, bool view_rate, bool geometry_may_refute)
    {
        const bool same = ricoh_counts_misses == ricoh_counts and beta_hit_fraction == beta_hit and view_rate_model == view_rate;
        ricoh_counts_misses = ricoh_counts;
        beta_hit_fraction = beta_hit;
        view_rate_model = view_rate;
        if (not same)
            for (std::size_t i = 0; i < views_.size(); ++i) recompute(i, geometry_may_refute);
    }
    /// Every channel's sum: what the per-channel dl's of the trace are differences of. The belief does NOT add this (place_belief.h).
    [[nodiscard]] float sum() const { float s = 0.f; for (const auto& v : views_) s += v.llr; return s; }
    /// Sc: zed + ricoh + geometry + support. Evidence that a door-SHAPED thing is here: it does not separate a door from a look-alike.
    /// Under the view-rate model the channels that count misses enter as ONE place-level term, door_rate_sum (the door's rate scale s integrated
    /// over every view at once), in place of their per-view values at s = 1.
    [[nodiscard]] float perceptual_sum() const
    {
        float s = 0.f;
        for (const auto& v : views_) s += v.llr_percept;
        if (not view_rate_model) return s;
        for (const auto& v : views_) s -= v.llr_rate;
        return s + float(door_rate_sum());
    }
    /// Place-level rate-scale integrals over miss-counting channels: v = s ~ LogNormal(0, σ_s) under D,
    /// v = u*s (u ~ U(0, 1]) under look-alike K, with per-camera blind probability kCameraBlindProb.
    /// Integrated on y = ln v over [-12, 6*σ_s] (512 coarse nodes + 64x refinement near peak); cached on version/flags.
    struct RateSums { double door = 0.0, lookalike = 0.0; bool any = false; };
    [[nodiscard]] RateSums rate_sums() const
    {
        const int flags = (ricoh_counts_misses ? 1 : 0) | (beta_hit_fraction ? 2 : 0);
        if (rate_cache_valid_ and rate_cache_version_ == version_ and rate_cache_flags_ == flags) return rate_cache_;
        constexpr int kNodes = 512, kRefine = 64, kHalf = 3;
        constexpr double sg = kDoorRateScaleSigma, y0 = -12.0, y1 = 6.0 * kDoorRateScaleSigma, dy = (y1 - y0) / kNodes;
        RateSums r;
        // Per-node marginals with per-view blind atom π0 and per-camera blind atom π_b:
        //   lD = Σ_cameras ln[π_b e^{ΣN} + (1 - π_b) e^{ΣD'}],  lN = Σ_cameras ΣN.
        // Place terms are ratios of integrals over v: door = ln ∫p_D e^{lD} - ln ∫p_D e^{lN}; lookalike uses p_K.
        const auto lse2 = [](double a, double b) { const double m = std::max(a, b); return m + std::log(std::exp(a - m) + std::exp(b - m)); };
        const auto both = [&](double y)
        {
            const double v = std::exp(y);
            std::array<double, 2> sd{0.0, 0.0}, sn{0.0, 0.0};
            std::array<bool, 2> has{false, false};
            for (const auto& vw : views_)
                for (std::size_t c = 0; c < vw.bern.size(); ++c)
                {
                    const auto& a = vw.bern[c];
                    if (a.n <= 0 or not (c == 0 or ricoh_counts_misses)) continue;
                    const double sh = beta_hit_fraction ? a.n / (a.n + 1.0) : 1.0;
                    const ViewLL ll = view_bern_ll(a.n, a.sum_q / a.n, a.sum_f / a.n, a.sum_hit_w, v);
                    sd[c] += sh * lse2(std::log(kViewBlindProb) + ll.n, std::log1p(-kViewBlindProb) + ll.d);
                    sn[c] += sh * ll.n;
                    has[c] = true;
                    r.any = true;
                }
            std::pair<double, double> out{0.0, 0.0};
            for (std::size_t c = 0; c < sd.size(); ++c)
                if (has[c])
                {
                    out.first += lse2(std::log(kCameraBlindProb) + sn[c], std::log1p(-kCameraBlindProb) + sd[c]);
                    out.second += sn[c];
                }
            return out;
        };
        const auto lw_d = [&](double y) { return -0.5 * (y / sg) * (y / sg); };
        const auto lw_k = [&](double y) { return y + 0.5 * sg * sg + std::log(0.5 * std::erfc((y + sg * sg) / (sg * std::numbers::sqrt2))); };
        // nodes (y, width, ℓ): the coarse midpoint grid, and around the likelihood's peak cell a 64× finer one (many views make the
        // posterior on y narrower than a coarse cell, and the midpoint rule then misses its mass by nats)
        struct Node { double y, w, l, d, n; };
        std::vector<Node> nodes;
        nodes.reserve(kNodes + 2 * kHalf * kRefine);
        int peak = 0;
        for (int i = 0; i < kNodes; ++i)
        {
            const double y = y0 + dy * (i + 0.5);
            const auto [d, n] = both(y);
            nodes.push_back({y, dy, d - n, d, n});
            if (nodes.back().l > nodes[peak].l) peak = i;
        }
        if (not r.any) { rate_cache_ = r; rate_cache_version_ = version_; rate_cache_flags_ = flags; rate_cache_valid_ = true; return r; }
        const int lo = std::max(0, peak - kHalf), hi = std::min(kNodes - 1, peak + kHalf);
        for (int i = lo; i <= hi; ++i) nodes[i].w = 0.0;   // replaced by the fine cells
        const double fy0 = y0 + dy * lo, fdy = dy / kRefine;
        for (int k = 0; k < (hi - lo + 1) * kRefine; ++k) { const double y = fy0 + fdy * (k + 0.5); const auto [d, n] = both(y); nodes.push_back({y, fdy, d - n, d, n}); }
        const auto lse = [&](auto&& wf, int which)   // which: 0 the prior alone, 1 with lD, 2 with lN
        {
            const auto val = [&](const Node& nd) { return wf(nd.y) + (which == 1 ? nd.d : which == 2 ? nd.n : 0.0); };
            double mx = -std::numeric_limits<double>::infinity();
            for (const auto& nd : nodes) if (nd.w > 0.0) mx = std::max(mx, val(nd));
            double acc = 0.0;
            for (const auto& nd : nodes) if (nd.w > 0.0) acc += nd.w * std::exp(val(nd) - mx);
            return mx + std::log(acc);
        };
        const double zn = lse(lw_d, 2) - lse(lw_d, 0);
        r.door = lse(lw_d, 1) - lse(lw_d, 0) - zn;
        r.lookalike = lse(lw_k, 1) - lse(lw_k, 0) - zn;
        rate_cache_ = r; rate_cache_version_ = version_; rate_cache_flags_ = flags; rate_cache_valid_ = true;
        return r;
    }
    [[nodiscard]] double door_rate_sum() const { return rate_sums().door; }
    /// Sk: the same views under a LOOK-ALIKE (place_belief.h's saturation). Geometry, support and the hits-only ricoh as under a door; no hole
    /// tests; the channels that count misses with ONE unknown rate fraction u ~ U(0, 1] for the whole place (view_bern_llr), integrated by the
    /// midpoint rule on 256 nodes (log-sum-exp). At u = 1 it is the door's own sum, so Sk never exceeds what a door-rate look-alike would give.
    [[nodiscard]] double lookalike_sum() const
    {
        if (not view_rate_model) return perceptual_sum() + depth_lookalike_shift();
        double shared = 0.0;
        for (const auto& v : views_) shared += double(v.llr_percept) - v.llr_det - v.llr_holes;
        for (const auto& v : views_)
            for (std::size_t c = 1; c < v.bern.size(); ++c)
            {
                const auto& a = v.bern[c];
                if (a.n <= 0 or ricoh_counts_misses) continue;
                const double sh = beta_hit_fraction ? a.n / (a.n + 1.0) : 1.0;
                shared += sh * ((a.sum_q > 0 and a.sum_hit_w > 0) ? (a.sum_hit_w / a.n) * a.hit_c : 0.0);   // hits-only ricoh: as under D
            }
        for (const auto& v : views_) if (v.fd.n > 0) shared += v.fd.sum_k / v.fd.n;   // the leaf depth under K (llr_holes took its D term out)
        // the rate channels: the look-alike's v = u·s integral (rate_sums)
        const RateSums rs = rate_sums();
        return rs.any ? shared + rs.lookalike : shared;
    }
    /// The physical part of the ledger: actuation (opened on command / failed attempts). Only a physical test separates a door from a look-alike.
    [[nodiscard]] float physical_sum() const { float s = 0.f; for (const auto& v : views_) s += v.llr - v.llr_percept; return s; }
    [[nodiscard]] std::span<const View> views() const { return views_; }
    /// Bumped on every mutation: a cheap signature, so a caller serialises (O(views) formats) only when the ledger changed.
    [[nodiscard]] std::uint64_t version() const { return version_; }

    [[nodiscard]] std::string serialise() const
    {
        const bool lidar = std::ranges::any_of(views_, [](const View& v) { return v.lid.n > 0; });
        const bool framed = lidar or std::ranges::any_of(views_, [](const View& v) { return v.geo.framed; });
        // VL4/VL5: one-model ledger; VL6: flag-off ledger with framed geometry.
        std::string s = std::format("VL{} {}", lidar ? 5 : framed ? (ricoh_counts_misses ? 4 : 6) : 3, views_.size());
        for (const auto& v : views_)
        {
            s += std::format(" {} {} {} {} {}", v.key.bearing, v.key.range, v.key.visit, v.actuation_llr, v.llr);
            for (const auto& a : v.bern) s += std::format(" {} {} {} {} {}", a.n, a.sum_q, a.sum_hit_w, a.sum_f, a.hit_c);
            s += std::format(" {} {} {} {} {} {}", v.geo.n, v.geo.sum_x, v.geo.sum_w, v.geo.mu0, v.geo.mu1, v.geo.s2);
            s += std::format(" {} {} {} {} {} {} {} {} {}", v.sup.n, v.sup.sum_x, v.sup.sum_w, v.sup.m.present_a, v.sup.m.present_b,
                             v.sup.m.present_outlier, v.sup.m.absent_a, v.sup.m.absent_b, v.sup.m.absent_outlier);
            s += std::format(" {}", v.sup.sum_q);
            if (framed) s += std::format(" {} {}", v.geo.framed ? 1 : 0, v.geo.sum_lg);
            if (lidar) s += std::format(" {} {}", v.lid.n, v.lid.sum);
        }
        if (std::ranges::any_of(views_, [](const View& v) { return v.fd.n > 0; }))
        {
            s += std::format(" FD2 {}", views_.size());
            for (const auto& v : views_) s += std::format(" {} {} {}", v.fd.n, v.fd.sum, v.fd.sum_k);
        }
        // "CV1 <nviews>": per view, per camera channel: raw(0/1) raw_q raw_f raw_hit_c cam_z — raw frames
        // before any modelled object, so a reader re-prices them against its claims.
        if (std::ranges::any_of(views_, [](const View& v) { return v.bern[0].raw or v.bern[1].raw; }))
        {
            s += std::format(" CV2 {}", views_.size());
            for (const auto& v : views_)
                for (const auto& a : v.bern)
                    s += std::format(" {} {} {} {} {} {} {} {}", a.raw ? 1 : 0, a.raw_q, a.raw_f, a.raw_hit_c, a.cam_z, a.raw_ci, a.raw_ciq, a.raw_cif);
        }
        return s;
    }

    /// Rejects any non-finite number. The stored llr is NOT trusted: every view is recomputed from its aggregate
    /// (geometry_may_refute must match the one used by the caller's recompute calls).
    ///   `one_model_mu1_sd` (nullopt = flag off): the ONE-MODEL reading of the string. A flag-off parse of a ledger a flag-on run wrote (VL4/VL5: frames' own
///   geometry terms, LiDAR openings, Ricoh aggregates that count misses) returns an EMPTY ledger, which the caller reads as "no ledger, keep the row's L":
///   those aggregates cannot be separated back into today's. A flag-on parse re-scores every legacy geometry aggregate with the current model (mu1_sd).
    static std::optional<ViewLedger> parse(std::string_view str, bool geometry_may_refute, bool ricoh_counts_misses = false,
                                           std::optional<float> one_model_mu1_sd = std::nullopt)
    {
        std::size_t pos = 0;
        const auto tok = [&]() -> std::string_view {
            while (pos < str.size() and str[pos] == ' ') ++pos;
            const std::size_t b = pos;
            while (pos < str.size() and str[pos] != ' ') ++pos;
            return str.substr(b, pos - b);
        };
        const auto num = [&](auto& out) {
            const auto t = tok();
            if (t.empty()) return false;
            const auto r = std::from_chars(t.data(), t.data() + t.size(), out);
            return r.ec == std::errc{} and r.ptr == t.data() + t.size();
        };
        const auto version = tok();
        const bool vl1 = version == "VL1", vl5 = version == "VL5", vl4 = version == "VL4" or vl5, vl6 = version == "VL6",
                   vl3 = version == "VL3" or vl4 or vl6, framed_fields = vl4 or vl6;
        if (not vl1 and not vl3 and version != "VL2") return std::nullopt;
        if (vl4 and not one_model_mu1_sd.has_value() and not ricoh_counts_misses) return ViewLedger{};   // written by a flag-on run, read by a flag-off one: empty (see above)
        std::size_t n = 0;
        if (not num(n)) return std::nullopt;
        ViewLedger L;
        L.ricoh_counts_misses = ricoh_counts_misses;
        L.geometry_one_sided = not one_model_mu1_sd.has_value() and not geometry_may_refute;
        for (std::size_t i = 0; i < n; ++i)
        {
            View v; bool ok = num(v.key.bearing) and num(v.key.range) and num(v.key.visit)
                              and num(v.actuation_llr) and num(v.llr);
            for (auto& a : v.bern)
                ok = ok and num(a.n) and num(a.sum_q) and num(a.sum_hit_w) and num(a.sum_f) and num(a.hit_c);
            ok = ok and num(v.geo.n) and num(v.geo.sum_x) and num(v.geo.sum_w) and num(v.geo.mu0) and num(v.geo.mu1) and num(v.geo.s2);
            if (not vl1)   // VL1 predates the support channel: it stays empty
                ok = ok and num(v.sup.n) and num(v.sup.sum_x) and num(v.sup.sum_w) and num(v.sup.m.present_a) and num(v.sup.m.present_b)
                     and num(v.sup.m.present_outlier) and num(v.sup.m.absent_a) and num(v.sup.m.absent_b) and num(v.sup.m.absent_outlier);
            if (vl3) ok = ok and num(v.sup.sum_q);
            else     v.sup.sum_q = v.sup.n;    // before the overlap existed every frame counted in full: q = 1
            if (framed_fields) { int fr = 0; ok = ok and num(fr) and num(v.geo.sum_lg); v.geo.framed = fr != 0; }
            if (vl5) ok = ok and num(v.lid.n) and num(v.lid.sum) and std::isfinite(v.lid.n) and std::isfinite(v.lid.sum) and v.lid.n >= 0;
            if (not ok) return std::nullopt;
            const auto fin = [](float x) { return std::isfinite(x); };
            ok = ok and fin(v.key.bearing) and fin(v.key.range) and fin(v.actuation_llr) and fin(v.llr)
                 and fin(v.geo.mu0) and fin(v.geo.mu1) and fin(v.geo.s2) and std::isfinite(v.geo.n)
                 and std::isfinite(v.geo.sum_x) and std::isfinite(v.geo.sum_w) and std::isfinite(v.sup.n) and std::isfinite(v.sup.sum_x)
                 and std::isfinite(v.sup.sum_w) and std::isfinite(v.sup.sum_q) and std::isfinite(v.geo.sum_lg) and support_in_domain(v.sup.m);
            for (const auto& a : v.bern)
                ok = ok and fin(a.hit_c) and std::isfinite(a.n) and std::isfinite(a.sum_q) and std::isfinite(a.sum_hit_w) and std::isfinite(a.sum_f);
            if (not ok) return std::nullopt;
            v.llr = 0.f;
            if (not v.geo.framed and v.geo.n > 0)
            {   // Rescore legacy aggregate into framed form so later frames cannot re-price it.
                v.geo.sum_lg = rescored_legacy_geometry(v.geo, one_model_mu1_sd, geometry_may_refute);
                v.geo.framed = true;
            }
            L.views_.push_back(v);
        }
        auto t = tok();
        if (t == "FD" or t == "FD2")
        {   // the leaf-depth block: one (n, sum[, sum_k]) per view, the view count repeated (FD: before the look-alike term, sum_k = sum)
            std::size_t m = 0;
            if (not num(m) or m != L.views_.size()) return std::nullopt;
            for (auto& v : L.views_)
            {
                if (not num(v.fd.n) or not num(v.fd.sum) or not std::isfinite(v.fd.n) or not std::isfinite(v.fd.sum) or v.fd.n < 0)
                    return std::nullopt;
                v.fd.sum_k = v.fd.sum;
                if (t == "FD2" and (not num(v.fd.sum_k) or not std::isfinite(v.fd.sum_k))) return std::nullopt;
            }
            t = tok();
        }
        if (t == "CV1" or t == "CV2")
        {
            std::size_t m = 0;
            if (not num(m) or m != L.views_.size()) return std::nullopt;
            for (auto& v : L.views_)
                for (auto& a : v.bern)
                {
                    int r = 0;
                    if (not num(r) or not num(a.raw_q) or not num(a.raw_f) or not num(a.raw_hit_c) or not num(a.cam_z)) return std::nullopt;
                    if (not std::isfinite(a.raw_q) or not std::isfinite(a.raw_f) or not std::isfinite(a.raw_hit_c) or not std::isfinite(a.cam_z)) return std::nullopt;
                    if (t == "CV2" and (not num(a.raw_ci) or not num(a.raw_ciq) or not num(a.raw_cif) or not std::isfinite(a.raw_ci)
                                        or not std::isfinite(a.raw_ciq) or not std::isfinite(a.raw_cif))) return std::nullopt;
                    a.raw = r != 0;
                    effective(a);   // o = c = 0 until the reader's claims re-price it (apply_cover)
                }
            t = tok();
        }
        if (not t.empty()) return std::nullopt;
        if (not tok().empty()) return std::nullopt;
        for (std::size_t i = 0; i < L.views_.size(); ++i) L.recompute(i, geometry_may_refute);
        return L;
    }

private:
    static void effective(BernoulliAgg& a)
    {
        if (not a.raw) return;
        // per frame: c_f = g + a·ci_f (ONE cause per sample: the image's masks explain only what no modelled object hides, a = 1 − o),
        // q_f' = c_f ⊕ a·q_f = g + a ci_f + a(1 − g) q_f − a² ci_f q_f, and the same for f — summed exactly from the raw sums
        const double vis = 1.0 - double(a.o), g = double(a.c);
        a.sum_q = a.n * g + vis * a.raw_ci + vis * (1.0 - g) * a.raw_q - vis * vis * a.raw_ciq;
        a.sum_f = a.n * g + vis * a.raw_ci + vis * (1.0 - g) * a.raw_f - vis * vis * a.raw_cif;
        const bool caused = g > 0.0 or (vis > 0.0 and a.raw_ci > 0.0);
        a.hit_c = (caused and a.sum_q > 0.0 and a.sum_f > 0.0) ? float(std::log(a.sum_q / a.sum_f)) : a.raw_hit_c;
    }
    /// The existing view a frame at this standpoint belongs to (the kernel in the header), and the frame's door-relative key.
    [[nodiscard]] std::tuple<std::size_t, float, float> locate(const Vec2f& cam_xy, const Vec2f& door_xy, const Vec2f& door_normal, float R, float spread_m, int visit) const
    {
        const Vec2f d = cam_xy - door_xy;
        const float range = d.norm();
        const float bearing = std::atan2(door_normal.x() * d.y() - door_normal.y() * d.x(), door_normal.dot(d));
        const float R_eff = std::hypot(R, spread_m);
        const float alpha = std::atan2(R_eff, range);
        std::size_t best = views_.size();
        float kbest = -1.f;
        for (std::size_t i = 0; i < views_.size(); ++i)
        {
            if (views_[i].key.visit != visit) continue;
            float db = std::fmod(bearing - views_[i].key.bearing, 2.f * std::numbers::pi_v<float>);
            if (db > std::numbers::pi_v<float>) db -= 2.f * std::numbers::pi_v<float>;
            if (db < -std::numbers::pi_v<float>) db += 2.f * std::numbers::pi_v<float>;
            const float dr = range - views_[i].key.range;
            const float k = std::exp(-0.5f * ((db / alpha) * (db / alpha) + (dr / R_eff) * (dr / R_eff)));
            if (k > kbest) { kbest = k; best = i; }
        }
        return {best < views_.size() and kbest >= 1.f - kbest ? best : npos, bearing, range};
    }

    std::vector<View> views_;
    std::uint64_t version_ = 0;
    mutable RateSums rate_cache_{};
    mutable std::uint64_t rate_cache_version_ = 0;
    mutable bool rate_cache_valid_ = false;
    mutable int rate_cache_flags_ = 0;
};
}  // namespace rc::door::core
