// view_ledger.h — Task 4 of the door-existence model: the VIEW LEDGER. One record per viewpoint per door, shared by every
// evidence channel. All frames of a view are ONE trial: the view's log-likelihood ratio is recomputed from its aggregate and
// REPLACES the view's previous contribution (never added to). Header-only, DSR-free.
//
// Absorption rule: a frame is scored against every existing view of the SAME visit with the kernel
//   k = exp(-1/2 [ (db/alpha)^2 + (dr/R_eff)^2 ]),  R_eff = hypot(R, spread_m),  alpha = atan(R_eff / d).
// k is P(same view | the two standpoints). Assigning the frame to the more probable hypothesis (k >= 1/2: same view; else a new
// view) is a MAP decision on a posterior, the same kind as door creation at L > 0. The discontinuity it causes is bounded by one
// view's llr; a soft split would create a view record per frame. Same standpoint: k = 1 (a parked stare is one trial).
// Views of different `visit` never merge.
// Domain: R > 0 and s2 > 0 are required inputs. On violation the frame is ignored: observe() returns npos and every add_* /
// recompute on an out-of-range index is a no-op, so it contributes exactly 0 (never NaN).
// add_* leave a view's llr STALE until recompute(v). Actuation accumulates (+=) by design: each satisfied command is one
// observation. All other channels are aggregates replaced on recompute.
// The kernel widths are the door's own scale R (half-diagonal), widened by the pose spread: a poorly known pose cannot tell
// two standpoints apart, so they are one view.
// Keys are door-relative: range = |cam - door|, bearing = angle of (cam - door) measured from door_normal. Both survive any
// change of room frame (rotation + translation) unchanged, so persisted ledgers stay valid after re-registration.
//
// Serialisation (one line, classic locale, std::from_chars, no commas/newlines — fits a CSV cell): whitespace-separated tokens
//   "VL2 <nviews>" then per view, 30 numbers: bearing range visit actuation_llr llr
//   then per Bernoulli channel (Zed, Ricoh): n sum_q sum_hit_w sum_f hit_c ; then geo: n sum_x sum_w mu0 mu1 s2;
//   then the fit-support channel: n sum_x sum_w present_a present_b present_outlier absent_a absent_b absent_outlier.
//   "VL3" appends the support channel's sum_q (the summed overlap q of its frames, see add_support) after that block.
//   "VL4" (written only when a view holds one-model geometry) appends per view: framed(0/1) sum_lg, the sum of the frames' own geometry terms.
//   "VL5" (written only when a view holds a LiDAR opening term) is VL4 plus per view: lidar_n lidar_sum (add_lidar).
//   "VL1" (the same without the support block) still parses, with an empty support channel; VL1/VL2 read as q = 1.
//   Any version may END with the leaf-depth block (written only when a view holds a leaf-depth term, frame_depth_model.h):
//   "FD2 <nviews>" then per view: fd_n fd_sum fd_sum_k (add_frame_depth; "FD" without sum_k still parses, sum_k = sum). A string without
//   it parses with every leaf-depth aggregate empty.
//   Then the raw-detector block (2026-12-13, fix 1): "CV1 <nviews>" then per view, per camera channel: raw raw_q raw_f raw_hit_c cam_z
//   (BernoulliAgg); "CV2" (fix 2) appends raw_ci raw_ciq raw_cif, the image's own cause. Without it the effective sums are taken as stored.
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
    double n = 0, sum_q = 0, sum_hit_w = 0, sum_f = 0; float hit_c = 0.f;   // EFFECTIVE: what every channel term reads (raw ⊕ the cover below)
    // ★RAW, before any modelled object (owner 12-13, fix 1 "re-price past views"): Σq and Σf_eff of the frames as the door's own front end
    // gave them, the camera model's hit constant and the camera's height. The effective sums are re-derived from these whenever the cover
    // (o, c) of this view's standpoint changes — so an object that appears AFTER the frames re-prices them. raw = false: a ledger written
    // before the raw block existed, whose sums are taken as they are.
    double raw_q = 0, raw_f = 0; float raw_hit_c = 0.f, cam_z = 0.f, o = 0.f, c = 0.f; bool raw = false;
    // ★THE IMAGE'S OWN CAUSE (owner 12-13, fix 2): per frame, ci = the rate at which panel-front masks on the door's predicted pixels report
    // a door (object_confusion.h image_confusion); kept as Σci, Σci·q, Σci·f so the effective sums stay exact (effective()).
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
/// ★DR2 (dr1acc_01/02/04: door_2 killed by −150..−184 nats in ONE geometry cycle): the term a LEGACY geometry aggregate stands for. The
/// legacy view term scored the view's mean x̄ with its LAST frame's controls as if s were known — w̄((x̄−mu0)² − (x̄−mu1)²)/2s² — so a
/// frame whose 2-3 controls happened to agree (store1 r2_door_2 view 4: s 0.0185) priced the whole view at +169, and the next frame,
/// with its own controls (s 0.154), re-priced it to +19. The aggregate keeps neither its frames nor their k: it is re-read as ONE
/// frame at its mean under the least-informative predictive consistent with it (k = 2 controls, ν = 1: Cauchy), weighted by its mean
/// weight; mu1_sd is the current model's (one-model) or the one it was written under, (mu1 − mu0)/s. Clamped one-sided like the legacy
/// branch when geometry may not refute. Returns the SUM the framed form keeps (term * n: recompute divides by n).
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

/// ★A VIEW'S FRAMES SHARE ONE DETECTION RATE (2026-12-12, door_22). The frames of one viewpoint are not independent trials: the detector
/// reports a given source from a given view at a rate θ of its own (lighting, angle, the mask model's quirks), and every frame of the view
/// draws from that same θ. A view of n frames with k (soft) hits is scored by its MARGINAL likelihood:
///   door D:        θ ~ Beta(κ m, κ (1 − m)),   m = μ ⊕ f,  μ = c · q̄          (q̄ the view's mean P(report | door), c the hit-weight scale)
///   nothing N:     independent false alarms at f = c · f̄                       (f̄ the view's mean f_eff)
///   look-alike K:  as D with μ → u · μ, u ∈ (0, 1] ONE unknown fraction for the whole PLACE (a door-shaped thing is reported at its own
///                  rate, persistently: in every frame of a view and in every view of the place), u ~ U(0, 1]; at u = 1 K is D exactly.
/// (a ⊕ b = a + b − ab: a frame reports when the source does or the detector false-alarms.) view_bern_llr(…, u) = ln p(k | rate u·μ) − ln p(k | N);
/// the binomial coefficient cancels, soft k enters through the Beta functions. D's view term is u = 1. K's place term (ViewLedger::lookalike_sum)
/// integrates u over ALL views at once, so the look-alike pays its Occam factor once per place, not once per view.
/// A long stare at a phantom (q̄ 0.3, no hit) is strong absence where one trial at the mean frame capped it at ln(1 − q̄); hits at a fraction of a
/// door's rate are explained better by K (u < 1) than by D; hits at a door's rate leave K ≈ D, so a perfect look-alike is held near ln(π_D/π_K)
/// by place_belief.h's saturation as before.
/// ★MEASURED (tools/fit_view_rate.py, 2026-12-12): κ and c by maximum marginal likelihood over the ZED views of the five REAL doors
///  (door_1, door_2, door_3, door_16, door_21) in door_concept/etc/door_views_log.csv.20261212_201258 (tour tourY_p1) and
///  .20261212_202249 (tourYw_p2): 72 views, 7934 frames. Per run: κ 17.8 / 10.0, c 0.64 / 0.86. A zero-inflated fit put P(θ = 0) at the
///  grid floor (no atom). door_22 and every candidate place were excluded.
inline constexpr double kViewRateConcentration = 11.2;   // κ
inline constexpr double kViewHitScale = 0.80;            // c
/// ★A VIEW THE DETECTOR IS BLIND IN (review C3, 2026-12-13). With probability π0 the detector does not report a door from a given viewpoint
/// at all (lighting, angle, a leaf state it was not trained on): that view's frames are false alarms only, exactly as under N, so its ratio
/// is 1. Every view term (door, and look-alike at every u) is the mixture ln[π0 + (1 − π0) e^ℓ]: a long stare with no hit tends to ln π0
/// instead of −κm ln n, and a view at a door's rate loses at most −ln(1 − π0). π0 is the posterior mean of a uniform prior after the
/// same 72 real-door views κ and c were measured on, none of them blind (the zero-inflated fit's atom sat at its grid floor):
/// 1 / (72 + 2). ⚑ Same source as κ and c (review I1): one world's real doors.
inline constexpr double kViewBlindProb = 1.0 / 74.0;     // π0
/// ★A CAMERA BLIND TO A WHOLE DOOR (π_b, ViewLedger::rate_sums): owner-approved 12-13; counted on the 5 doors of this world, re-measure on a
/// second world. 5 real doors, none blind, uniform prior: posterior mean 1 / (5 + 2).
inline constexpr double kCameraBlindProb = 1.0 / 7.0;    // π_b
/// ★THE DOOR'S OWN RATE SCALE (owner 12-13, #5). The detector model predicts a door's report rate c·q̄ up to one factor s per PLACE (this door's
/// paint, frame, the way it is seen): s ~ LogNormal(0, σ_s). σ_s = ln 2: "a door's rate is known to within a factor of two". ⚑ GENERIC, not
/// measured. D's detector evidence is integrated over s for the whole place, as K's is over u (ViewLedger::perceptual_sum / door_rate_sum).
inline constexpr double kDoorRateScaleSigma = 0.40546510810816438;   // σ_s = ln 1.5
/// The two log-marginals of one view's frame sequence (view_bern_llr's parts): d under D at rate multiplier u, n under N, whose persistent
/// reporter is door-like at the SAME multiplier (★2026-12-13, fix 2: a reporter "that reports as a door would" shares the door's rate scale;
/// pinned at the nominal rate it let D's scale out-explain N whenever hits ran above the nominal rate, e.g. under an image cause).
/// Their difference at u is view_bern_llr before its blind-view atom. {0, 0} when the view says nothing.
struct ViewLL { double d = 0.0, n = 0.0; };
[[nodiscard]] inline ViewLL view_bern_ll(double n, double q_bar, double f_bar, double k, double u = 1.0)
{
    if (not (n > 0.0 and q_bar > 0.0)) return {};
    k = std::clamp(k, 0.0, n);
    // q̄ is P(report | door) with every other cause of a report in it, f̄ P(report | no door) (ledger aggregates: with modelled objects on the
    // sightlines both carry their confusion rate, ViewLedger::add_bernoulli). The door's OWN rate is the r with r ⊕ f̄ = q̄; D reports at
    // c·r ⊕ c·f̄, N at c·f̄. (Before 2026-12-13 μ = c·q̄ and f was clamped under it: a confusion rate in both was then counted twice under D.)
    const double fb = std::clamp(f_bar, 0.0, 1.0 - 1e-9);                                   // clamp: a probability
    const double mu = std::clamp(kViewHitScale * (q_bar - fb) / (1.0 - fb), 0.0, 1.0);    // clamp: a probability
    const double f = std::clamp(kViewHitScale * fb, 1e-12, 1.0 - 1e-9);                    // clamp: a probability (and ln f finite)
    const double r = std::clamp(u * mu, 0.0, 1.0);
    const double m = std::clamp(r + f - r * f, 1e-12, 1.0 - 1e-9);
    const double a = kViewRateConcentration * m, b = kViewRateConcentration * (1.0 - m);
    const auto lbeta = [](double x, double y) { return std::lgamma(x) + std::lgamma(y) - std::lgamma(x + y); };
    // SOFT hits (association weights): the fractional part t of k weights the two integer counts ⌊k⌋, ⌈k⌉ GEOMETRICALLY, (1 − t)·ln P(⌊k⌋) +
    // t·ln P(⌈k⌉): the association weight tempers the hit's likelihood, as the legacy channel's w·hit_c does (and every other channel's).
    // (Continuing B(k + a, ·) to fractional k charged a 0.01-weight stray hit like a whole one once a = κ f is far below 1, as it is for N:
    // +3.6 nats from nothing. The arithmetic mixture used 2026-12-13 read w as P(a hit happened) and so threw a 0.87-weight hit away
    // wherever P(hit) is far below 1 − w: +0.12 for a hit worth +3.1, test_door_core_existence open_door_survives_face_on_views.)
    const double k0 = std::floor(k), t = k - k0, k1 = std::min(n, k0 + 1.0);
    const auto ln_seq = [&](double aa, double bb)
    {
        const double l0 = lbeta(k0 + aa, n - k0 + bb) - lbeta(aa, bb);
        if (not (t > 0.0)) return l0;
        const double l1 = lbeta(k1 + aa, n - k1 + bb) - lbeta(aa, bb);
        return (1.0 - t) * l0 + t * l1;
    };
    const double ln_d = ln_seq(a, b);
    // N: the false alarms of one view share ONE rate as well (the same detector at the same viewpoint; review C2/C3, 2026-12-13): θ_N ~
    // Beta(κ f, κ (1 − f)), the concentration the door's frames showed (⚑ assumed common to both sources: it is the detector's frame-to-frame
    // correlation, not the source's). Independent false alarms made N's view marginal an n-frame product: a hit stream at a door's rate
    // scored +100..+900 nats per view, and a long hitless stare turned POSITIVE (N's e^{−n f} fell faster than D's polynomial tail: +94.6 at
    // 20000 frames), while every other channel is one trial per view.
    const double an = kViewRateConcentration * f, bn = kViewRateConcentration * (1.0 - f);
    // ★...and an empty place hosts a PERSISTENT reporter in a given view with ρ = f̄ / q̄ (owner 12-13, #4). detector_llr.h's false_alarm is
    // P(report | no door) per VIEW at full visibility, passing the door's own front end (f_eff = fa·q/hr): per view, a door-like thing that
    // reports as a door would (at the door's rate at the multiplier under test, fix 2 2026-12-13) with odds fa/hr against the door.
    // N = (1 − ρ)·stray frames + ρ·reporter, so a view whose every frame reports is worth at most −ln ρ = ln(hr/fa), the legacy hit constant,
    // now derived; more frames cannot buy more (the +9.5 per view that outvoted the support channel, test_door_core_existence 593). With a
    // modelled object hiding the whole place f̄ = q̄: ρ = 1, N is D at r = 0 and the view is worth exactly 0.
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
        if (c == Channel::Ricoh and not (hit_w > 0.f) and not ricoh_counts_misses) return;   // ★RICOH IS HITS ONLY (Pablo 2026-11-08): a frame without a detection is no trial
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
    /// ★THE COVER OF EVERY VIEW, RE-DERIVED (owner 12-13, fix 1). cover_of(cam) -> {o, c} (object_confusion.h object_cover against the CURRENT
    /// claims). Each view's camera is put back from its door-relative key (range, bearing from door_normal) and its channel's height; a view
    /// whose (o, c) changed is recomputed. Exact for the sums: q ⊕ c and f_eff are linear in q, so Σ_i (q_i (1 − o)) ⊕ c = n c + (1 − c)(1 − o) Σ q_i.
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
    /// One frame of the fit's own support: x = the clutter share of this door's fit this cycle, weight w (the pose overlap κ).
    /// q = P(the window the fit scored lies on the opening it stands for): the expected overlap of the fit's aperture with the
    /// true one given the aperture's along-wall uncertainty (door_opening_edges.h aperture_overlap). With probability 1 - q the
    /// frame looked at wall beside the opening, which a door and no door predict alike: the view's support term is the mixture
    /// log((1 - q) + q e^l) — l itself at q = 1, nothing at q = 0, continuous between (clean35, 2026-11-10: a one-viewpoint hinge
    /// flip moved a real door's fit 0.6-0.8 m onto plain wall, sigma_s 0.42 m, and ONE support row there deleted it).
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
            // one-model: one frame cannot decide a view, so the view's mean frame term counts n/(n + 1): a neutral pseudo-frame (zero evidence)
            // joins the mean. (Task 6's Beta(1,1) hit fraction (sum hit_w + 1)/(n + 2) turned a MISS into positive evidence:
            // its pseudo-hits are worth hit_llr whatever q says; one q = 0.08 miss was worth +0.46 nats and a view of misses at q = 0.4 +0.09.)
            const float qb = float(a.sum_q / a.n), fb = float(a.sum_f / a.n), db = float(a.sum_hit_w / a.n);
            const double sh = beta_hit_fraction ? a.n / (a.n + 1.0) : 1.0;
            if (view_rate_model and (i == 0 or ricoh_counts_misses))
            {   // a channel that counts misses: the view's frames share one detection rate (view_bern_llr; 2026-12-12). Its look-alike
                // counterpart is integrated over the place in lookalike_sum (one fraction u for every view).
                const float lr = float(sh * view_bern_llr(a.n, a.sum_q / a.n, double(fb), a.sum_hit_w));
                l += lr;
                rate += lr;
                continue;
            }
            // (view_rate_model off: one trial at the view's mean frame, the model before 2026-12-12; on: the ricoh, hits only)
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
    /// Existence.ViewRateModel (2026-12-12): the channels that count misses are scored by view_bern_llr (one detection rate per view) and the
    /// look-alike gets its own likelihood (lookalike_sum). false = one trial at the view's mean frame, Sk = Sc (set by observe_place; not persisted).
    bool view_rate_model = false;
    bool beta_hit_fraction = false;   // one-model: a view's mean frame term counts n/(n + 1), one neutral pseudo-frame (set by observe_place; not persisted)
    /// DR2: the flag-off geometry channel with GeometryMayRefute false: a framed view's term is clamped at 0 (spec §8.5, the legacy rule). Set by the
    /// owner (observe_place) and by parse() (flag-off, may not refute). One-model geometry is two-sided: false there.
    bool geometry_one_sided = false;

    /// ★THE MODEL FLAGS ARE PART OF WHAT THE SUMS MEAN (review C1, 2026-12-12). A ledger parsed from a memory row, or built under other
    /// flags, holds views scored under the OLD flags; setting a flag alone re-scores only the views touched afterwards, and a belief that
    /// remembered its evidence against the old sums is silently re-priced. configure() sets every flag and, when any changed, recomputes
    /// EVERY view, so the sums always mean one model. Call it before remember() and at the top of every update.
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
    /// ★THE RATE SCALES, ONE PER PLACE (owner 12-13, #5; kDoorRateScaleSigma). Over the channels that count misses, the place's views share
    /// one rate multiplier v on the door's nominal rate c·r: under D, v = s ~ LogNormal(0, σ_s) (the door's own scale); under K, v = u·s with u ~
    /// U(0, 1] (a look-alike at a fraction of what a DOOR there would give, s included). On y = ln v: p_D(y) = φ(y/σ_s)/σ_s and p_K(y) =
    /// e^{y + σ_s²/2}·(1 − Φ((y + σ_s²)/σ_s)) (the ex-Gaussian of x − t, x ~ N(0, σ_s²), t = −ln u ~ Exp(1)). Each term is ln E[exp Σ_views
    /// view_bern_llr(…, v)]. Without s D was pinned to the nominal rate and any door reported at a fraction of it (an open leaf, soft association
    /// weights) was explained better by K at u < 1 (−19.9 at 25 views of half rate); with s under D alone, hits above the nominal rate were
    /// out of K's reach and vision grew without bound (a 3 m candidate born after 114 hit views). Under both, D/K at a given v is the prior
    /// ratio p_D(y)/p_K(y), bounded on the reachable range: the saturation at −ln λ holds up to that ratio.
    /// Midpoint rule on y over [−12, 6σ_s], 512 nodes, 64× finer over the 7 cells around the likelihood's peak; log-sum-exp; both weights
    /// normalised on the same grid. Cached on version() and the flags.
    struct RateSums { double door = 0.0, lookalike = 0.0; bool any = false; };
    [[nodiscard]] RateSums rate_sums() const
    {
        const int flags = (ricoh_counts_misses ? 1 : 0) | (beta_hit_fraction ? 2 : 0);
        if (rate_cache_valid_ and rate_cache_version_ == version_ and rate_cache_flags_ == flags) return rate_cache_;
        constexpr int kNodes = 512, kRefine = 64, kHalf = 3;
        constexpr double sg = kDoorRateScaleSigma, y0 = -12.0, y1 = 6.0 * kDoorRateScaleSigma, dy = (y1 - y0) / kNodes;
        RateSums r;
        // ★A CAMERA BLIND TO THIS DOOR (owner 12-13, #7): with probability π_b a camera's detector does not report this particular door from
        // ANY view (a leaf state, finish or frame it was not trained on), and its frames there are N's: ratio 1. Each camera's place term
        // is ln[π_b + (1 − π_b)·e^{Σ_views ℓ}], under D and K alike (a property of the detector, not of the source). π_b = kCameraBlindProb = 1/7:
        // owner-approved 12-13; counted on the 5 doors of this world, re-measure on a second world. (Consequence: silence alone floors a place's
        // camera term at ln π_b = −1.95, so a phantom held up by other channels is not removed by the cameras; test_door_view_rate (k).) Without it a ricoh-seen door that the ZED never
        // reported was out-explained by K at u → 0 (Sk − Sc = +11, test_door_open_leaf 2); with it the ZED's silence costs at most
        // −ln π_b per camera per place.
        // per node: lD = Σ_cameras ln[π_b e^{ΣN} + (1 − π_b) e^{ΣD'}] (ΣD' = Σ_views ln[π0 e^{n_v} + (1 − π0) e^{d_v}], the blind-view atom) and
        // lN = Σ_cameras ΣN, the marginals of the counting channels at multiplier v (view_bern_ll). The PLACE terms are then ratios of
        // integrals over v: door = ln ∫p_D e^{lD} − ln ∫p_D e^{lN} (N's door-like reporter takes the door's scale prior), lookalike likewise
        // with p_K in the numerator. ℓ (the node's value used to place the fine grid) is lD − lN.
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
        // the model before 2026-12-12: a look-alike's evidence is a door's (Sk = Sc), but for the leaf depth, the one channel that says K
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
        // VL4/VL5: a flag-on ledger (framed geometry, Ricoh counting misses, LiDAR). DR2: VL6 = a FLAG-OFF ledger with framed geometry
        // (hits-only Ricoh, no LiDAR) — VL3's fields + the framed pair, readable by both.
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
        // "CV1 <nviews>" (fix 1, 2026-12-13): per view, per camera channel: raw(0/1) raw_q raw_f raw_hit_c cam_z — the frames before any
        // modelled object, so a reader re-prices them against ITS claims. A string without it: effective sums as stored (raw = 0).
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
            {   // DR2: a legacy aggregate, flag on or off, is re-read under the frame predictive (rescored_legacy_geometry) and is from now on
                // a framed view: no later frame re-prices it.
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
