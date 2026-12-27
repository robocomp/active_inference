/*
 * countable_belief.cpp  —  AI2 bed belief implementation (single floor-anchored box)
 *
 * The bed-specific model hooks behind CountableBelief: ONE box SDF (floor-anchored, z∈[0,H]),
 * the soft [box, clutter] mixture responsibilities + the clutter-inclusive free energy, the finite-difference
 * (slope-clamped) Jacobian, the optional YOLO-independent LiDAR range factor, and self_test(). All Bayesian
 * bookkeeping (predict / GN-MAP / Woodbury) lives in common/ai_belief/recursive_laplace.h; this file feeds it.
 *
 * Deliberately minimal vs table_belief: no legs, no top slab, no w↔h symmetry fold / orientation-mode
 * accumulator, no footprint-moment / coverage / free-space / depth-tilt machinery.
 */

#include "countable_belief.h"
#include "countable_face_obs.h"   // step 3b
#include "countable_visible_part.h"   // step 3: the renderer
#include "countable_mask_membership.h"   // projection_sigma_px
#include "countable_frame_fe.h"   // GF2: the outlier mixture in the engine's three-way move posterior
#include "countable_containment.h"
#include "countable_interpenetration.h"   // NI1 v2: the published pose as an estimate projection (project_published)
#include "countable_room_walls.h"   // WF1: polygon edges as walls
#include "../../common/ai_belief/wall_attachment.h"   // WF1: the wall-attachment factor

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>
#include <cstdlib>

namespace rc
{

// ─── SDF (common/ai_belief/parts_geometry.h: the one parts table, K2a) ─────────────────────────────────────────

// Signed distance to the whole fitted box: centre (cx, cy, zc), half extents (w/2, h/2, half), yaw. Floor-anchored: zc = half =
// H/2; hanging (VerticalSpan): zc = H − e/2, half = e/2.
float CountableBelief::sdf_box(const Eigen::Vector3f& p, const CountableBeliefState& s) const
{
    return rc::ai::parts::envelope_sdf(rc::ai::parts::to_local(p, s.cx, s.cy, s.yaw), s.w, s.h, s.H, params_.span());
}

// The headboard panel: local x ∈ [−w/2, w/2], y ∈ [h/2 − t, h/2] (the back, +Y), z ∈ [0, headboard_h_m].
float CountableBelief::sdf_headboard(const Eigen::Vector3f& p, const CountableBeliefState& s) const
{
    return rc::ai::parts::panel_sdf(rc::ai::parts::to_local(p, s.cx, s.cy, s.yaw), s.w, s.h, parts_table());
}

// The model's solid: box ∪ panel, or the [[shape.part]] boxes ∪ panel (solid = "parts").
float CountableBelief::sdf_compound(const Eigen::Vector3f& p, const CountableBeliefState& s) const
{
    return rc::ai::parts::sdf(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, parts_table(), params_.span());
}

float CountableBelief::sdf_prim(const Eigen::Vector3f& p, const CountableBeliefState& s, int) const
{
    // prim == 0: the whole solid, ONE primitive (the engine's mixture is unchanged). With a staged camera origin (EC1, below): the
    // range residual r = t − ρ on the ray's continuous entry; 0 when the camera sits in the solid (no box term; its weight is 0).
    if (not view_origin_) return sdf_compound(p, s);
    rc::ai::parts::CameraBoxRay c;
    if (not camera_ray(p, s, c)) return 0.0f;
    return c.t - (p - *view_origin_).norm();
}

// EC1 (engine convergence, step A): a camera point's BOX term under a SOFT silhouette. WHO OWNS WHICH EVIDENCE — one likelihood per
// point, never two (TB1 r3's ownership; only its hit/miss switch became a probability):
//  · with Model.CameraVisibility and the update's camera origin staged (view_origin_, set by update_persistent_cycle around the
//    engine's update only), the box component's density for a point p at range ρ along its ray is
//        p_box(p | θ) = Φ(m/σ_lat) · N(t − ρ; 0, R)
//    m = the signed LATERAL margin of p inside the solid's silhouette seen from the camera, t = the ray's continuous slab entry
//    (parts_geometry.h camera_box_rays): Φ(m/σ_lat) is the probability that the ray, whose direction is known to σ_lat, passes
//    inside the silhouette; the remaining mass 1 − Φ puts no box density on this ray, where the point is the clutter / wall /
//    foreign components' — TB1 r3's rule for a missed ray, which this reproduces exactly as σ_lat → 0. Nothing is counted twice:
//    one mixture per point, whose box term is this density. The solid must be ONE convex box (the table's top slab): a union would
//    need the first-crossing order over boxes, refused loudly in update_persistent_cycle rather than approximated;
//  · σ_lat = Model.PixelSigmaOverF·ρ: the noise of the ray's DIRECTION (σ_px/f, the sensor model's transverse std per metre of
//    range), at the point's range, where m is measured — no new constant. Hit or miss is a question about the ray's direction
//    against the silhouette; the point's other terms are not: σ_base (on-surface / model mismatch, in R) and AI2RangeNoiseLatPerM
//    (the fitter's per-frame deprojection growth, whose shared part the camera common-mode latent b_cam carries). Measured (EC1
//    round A1, σ_lat² = σ_base² + (AI2RangeNoiseLatPerM·ρ)² ≈ (5.8 cm)²): every face stood ≈ 3σ_lat outside the points (w 2.42 for
//    1.80) — the next point;
//  · STATED: with mask points only, nothing says where the solid ENDS beyond the outermost points (the mask's complement, the
//    non-mask pixels beside the silhouette, is not in the frame — TB1's "mask-silhouette free space", unbuilt). A point at the true
//    edge has Φ = ½, so the soft term pulls each face outward until the class prior's gradient balances log Φ's, about 3σ_lat —
//    ≈ 1 cm at 2.5 m with the pixel noise. The hard model put the face exactly on the outermost point, as a cliff;
//  · in the engine: the residual (d, J) = (t − ρ, ∂t) at R as before, and the weight's −log Φ(z) as the second Gauss-Newton term
//    point_aux (persistent_engine.h): a unit-variance pseudo-residual with −log Φ's exact gradient and curvature, both weighted by
//    the box responsibility. Folding the two into one residual (d² = r² − 2R log Φ, EC1 round A1) gave a rank-one curvature that
//    under-reports the silhouette direction by up to ~70× wherever the point also carries a range error — the steps overshot;
//  · otherwise (CameraVisibility off, or no origin staged: the offer's synthesised looks and energies queried outside an update)
//    the nearest-face SDF, bit for bit as before. STATED: the look prediction (offer / EIG) still runs the nearest-face likelihood
//    for this class while the fit runs this one; staging the look's own camera there is the follow-up (TB1 r3, unchanged).
bool CountableBelief::camera_ray(const Eigen::Vector3f& p, const CountableBeliefState& s, rc::ai::parts::CameraBoxRay& c) const
{
    c = {};
    rc::ai::parts::camera_box_rays(*view_origin_, p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, parts_table(), params_.span(),
                                   [&](const rc::ai::parts::CameraBoxRay& r) { c = r; });
    return c.box >= 0;
}
float CountableBelief::lateral_sigma_at(const Eigen::Vector3f& p) const
{
    return params_.pixel_sigma_over_f * (p - *view_origin_).norm();
}
double CountableBelief::camera_log_box(const Eigen::Vector3f& p, const CountableBeliefState& s, float R, rc::ai::parts::CameraBoxRay* out) const
{
    rc::ai::parts::CameraBoxRay c;
    const bool ok = camera_ray(p, s, c);
    if (out) *out = c;
    if (not ok) return -std::numeric_limits<double>::infinity();
    const double r = double(c.t) - double((p - *view_origin_).norm());
    return rc::ai::parts::log_Phi(double(c.m) / double(lateral_sigma_at(p))) - 0.5 * r * r / double(std::max(1e-9f, R));
}
// EC1: the weight's pseudo-residual (persistent_engine.h point_aux): e and √κ from z = m/σ_lat, ∂m by central differences on the
// HELD facet (parts_geometry.h camera_box_ray_on), so a difference never straddles the min over facets. Jq: on the proportions.
bool CountableBelief::camera_aux(const Eigen::Vector3f& p, const CountableBeliefState& s, float& e, Eigen::Matrix<float, 6, 1>& J,
                                 float* Jq) const
{
    if (not view_origin_) return false;
    rc::ai::parts::CameraBoxRay c;
    if (not camera_ray(p, s, c)) return false;
    const double sig = double(lateral_sigma_at(p));
    double sk = 0.0;
    e = float(rc::ai::parts::log_Phi_pseudo_residual(double(c.m) / sig, sk));
    const auto T = parts_table();
    const auto span = params_.span();
    const float h = params_.fd_eps;
    const auto m_at = [&](const CountableBeliefState& t)
    {
        float tt = 0.0f, mm = 0.0f;
        (void)rc::ai::parts::camera_box_ray_on(c, *view_origin_, p, t.cx, t.cy, t.H, t.w, t.h, t.yaw, T, span, tt, mm);
        return mm;
    };
    const Eigen::Matrix<float, 6, 1> base = s.vec();
    for (int j = 0; j < 6; ++j)
    {
        Eigen::Matrix<float, 6, 1> vp = base, vm = base;
        vp(j) += h; vm(j) -= h;
        const double dm = (double(m_at(CountableBeliefState::from_vec(vp))) - double(m_at(CountableBeliefState::from_vec(vm)))) / (2.0 * double(h));
        J(j) = std::isfinite(dm) ? float(sk * dm / sig) : 0.0f;
    }
    if (Jq)
    {
        *Jq = 0.0f;
        auto& v = const_cast<std::vector<double>&>(q_now());
        if (not v.empty())
        {
            const double q0 = v[0];
            v[0] = q0 + double(h); const double mp = m_at(s);
            v[0] = q0 - double(h); const double mn = m_at(s);
            v[0] = q0;
            const double dm = (mp - mn) / (2.0 * double(h));
            *Jq = std::isfinite(dm) ? float(sk * dm / sig) : 0.0f;
        }
    }
    return true;
}

// ─── Mixture responsibilities ────────────────────────────────────────────────────────────────────

// Un-normalised mixture components u[0]=box, u[1]=clutter, u[2]=wall, and their sum = the marginal likelihood
// numerator p(point|model) ∝ Σ_k π_k N(d_k; 0, R). The FREE ENERGY reads −log(sum); the clutter term keeps a
// far/misfit point at a large real penalty (−log clutter likelihood) rather than silently zeroing the energy.
//
// The WALL component is the room's already-inferred surface entering as a COMPETING EXPLANATION. Its distance
// is to the vertical plane through the nearest room-polygon edge (the wall spans all z, so only the horizontal
// offset matters), widened by the polygon/localization slack. Consequences, both automatic:
//   • a point on the wall gets u[2] ≫ u[0] ⇒ its BOX responsibility collapses ⇒ zero GN pull on the geometry,
//     so a wall mislabel can no longer drag the fitted box;
//   • the marginal likelihood is already high there WITHOUT a box ⇒ box_log_evidence_gain ≈ 0 ⇒ the bed
//     hypothesis earns no birth/existence evidence from wall points.
// A real bed is unaffected: its VISIBLE faces stand a depth off the wall plane, so their points keep u[0].
// Only the back face (which the camera never sees) is ambiguous, which is honest.
float CountableBelief::mixture_unnormalized(const Eigen::Vector3f& p, const CountableBeliefState& s,
                                               float R, std::array<float, 3>& u) const
{
    if (view_origin_)   // EC1: the soft-silhouette box term (sdf_prim's comment), from the log domain
        return point_mix_.unnormalized(params_, p, R, LogTerm{camera_log_box(p, s, R)}, u);
    return point_mix_.unnormalized(params_, p, R, SdfTerm{sdf_compound(p, s)}, u);
}

// The wall component and its prior weight live in PointMixture (countable_point_mixture.h), moved verbatim.
float CountableBelief::wall_component_frac() const { return point_mix_.wall_component_frac(params_); }
float CountableBelief::wall_component(const Eigen::Vector3f& p, float R, float pw) const { return point_mix_.wall_component(params_, p, R, pw); }

std::array<float, 3> CountableBelief::responsibilities(const Eigen::Vector3f& p,
                                                          const CountableBeliefState& s, float R) const
{
    if (view_origin_) return point_mix_.responsibilities(params_, p, R, LogTerm{camera_log_box(p, s, R)});
    return point_mix_.responsibilities(params_, p, R, SdfTerm{sdf_compound(p, s)});
}

float CountableBelief::mean_energy(const std::vector<Eigen::Vector3f>& pts,
                                      const CountableBeliefState& s, float R) const
{
    if (pts.empty()) return 0.0f;
    double acc = 0.0, wacc = 0.0;
    std::array<float, 3> u{};
    for (const auto& p : pts)
    {
        const float sum = mixture_unnormalized(p, s, R, u);
        acc  += -std::log(std::max(1e-30f, sum));
        wacc += (sum > 0.0f) ? (u[2] / sum) : 0.0;
    }
    dbg_wall_resp_ = static_cast<float>(wacc / static_cast<double>(pts.size()));
    return static_cast<float>(acc / static_cast<double>(pts.size()));
}

// The SAME mixture with the box component deleted: how well the scene explains these points with no bed in
// it. Independent of the box state by construction, hence no State argument. Paired with mean_energy() this
// gives the log Bayes factor for "a bed is here" (box_log_evidence_gain).
float CountableBelief::mean_energy_no_box(const std::vector<Eigen::Vector3f>& pts, float R) const
{
    if (pts.empty()) return 0.0f;
    const float eps = std::clamp(params_.clutter_frac, 0.0f, 0.99f);
    const float pw  = wall_component_frac();
    const float cs  = params_.clutter_scale_m;
    // Renormalise the surviving components so the comparison is between two proper models, not between a
    // 3-component mixture and a deficient 2-component one (that alone would fake a gain for every point).
    const float z   = std::max(1e-6f, eps + pw);
    const float inv2R = 0.5f / std::max(1e-9f, R);
    const float uc  = (eps / z) * std::exp(-cs * cs * inv2R);
    double acc = 0.0;
    for (const auto& p : pts)
        acc += -std::log(std::max(1e-30f, uc + wall_component(p, R, pw / z)));
    return static_cast<float>(acc / static_cast<double>(pts.size()));
}

// ─── Jacobian (central finite difference, slope-clamped) ───────────────────────────────────────────

Eigen::Matrix<float, 6, 1> CountableBelief::sdf_jacobian(const Eigen::Vector3f& p,
                                                            const CountableBeliefState& s, int prim) const
{
    Eigen::Matrix<float, 6, 1> J;
    const Eigen::Matrix<float, 6, 1> base = s.vec();
    const float e = params_.fd_eps;
    const float g = params_.jac_slope_clamp;
    const auto T = parts_table();
    const auto span = params_.span();
    // EC1: with a staged camera origin, the derivative of the ray's entry t on the entry axis HELD at θ (a smooth plane crossing), so
    // a difference never straddles the max over the slab entries (TB1 r2 N4's rule, on the continuous entry). No box on the ray
    // (the camera inside the solid): no term, J = 0.
    rc::ai::parts::CameraBoxRay c;
    const bool on_ray = view_origin_ and camera_ray(p, s, c);
    if (view_origin_ and not on_ray) return Eigen::Matrix<float, 6, 1>::Zero();
    // Without an origin: classes without Model.CameraVisibility keep the historic difference of sdf_prim, bit for bit; a
    // CameraVisibility class outside an update differences the nearest-face SDF on its ACTIVE PIECE (parts_geometry.h sdf_piece):
    // measured with 5 mm–3 cm depth noise, leg points jittering across the base region's face (its clamp max(d, 0)) got differences
    // that cut the cy/h slope ratio (0.84 : −0.50 against 1 : −0.5), information on the FAR face no point measures (TB1 r2).
    const auto piece = rc::ai::parts::sdf_piece(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, span);
    const auto at = [&](const CountableBeliefState& t)
    {
        if (on_ray)
        {
            float tt = 0.0f, mm = 0.0f;
            (void)rc::ai::parts::camera_box_ray_on(c, *view_origin_, p, t.cx, t.cy, t.H, t.w, t.h, t.yaw, T, span, tt, mm);
            return tt;   // ρ is constant in θ
        }
        if (not params_.camera_visibility) return sdf_prim(p, t, prim);
        return rc::ai::parts::sdf_on_piece(piece, p, t.cx, t.cy, t.H, t.w, t.h, t.yaw, T, span);
    };
    for (int j = 0; j < 6; ++j)
    {
        Eigen::Matrix<float, 6, 1> vp = base, vm = base;
        vp(j) += e; vm(j) -= e;
        const float slope = (at(CountableBeliefState::from_vec(vp)) - at(CountableBeliefState::from_vec(vm))) / (2.0f * e);
        // CLAMP the slope: a non-smooth SDF seam can spike a per-DOF slope and blow up the information.
        J(j) = std::clamp(slope, -g, g);
    }
    return J;
}

// ─── Constraints / canonical form ──────────────────────────────────────────────────────────────────

// Per-GN-iteration representation fold: wrap yaw. NO size floor (SF1, owner ruling 12-09).
//
// Until SF1 this floored w, h, H at 0.10 m, so a 0.07 × 0.09 m cup came out 0.10 × 0.10 and any accuracy check (NEES) would
// have scored the clamp, not the estimate. What keeps an extent physical is now the generative model, in two parts:
//   · the class size PRIOR N(μ_k, σ_k²) on H, w, h (prior_cov_diag; counted once on the persistent path, every cycle on the
//     legacy one). Its σ_k is the class's honest predictive spread, so a small object is held by the data where the data
//     reaches and by μ_k ± σ_k where it does not — no extra term. Every shipped class has μ_k/σ_k ≥ 2.5 (the table's round/
//     square long side 1.02/0.40, hood width 0.90/0.30, chair 0.483/0.093, the rest ≥ 5), so the prior alone puts ≤ 0.6 % of
//     its mass at an extent ≤ 0, and no σ needs widening or a floor to keep a size a size;
//   · the size's SUPPORT, (0, ∞): an extent ≤ 0 is not a box (the SDF of a negative half-extent is no surface), so its
//     density is zero and its energy +∞. in_support() states that domain and both engines honour it as the energy would — the
//     persistent LM rejects such a candidate and raises λ (shorter, more gradient-like steps, which from a feasible iterate end
//     inside), the recursive-Laplace GN halves the step until the candidate is inside. That is the constraint's own energy, not
//     a floor: inside the support the likelihood and the prior are untouched, and no admissible size is ever moved.
// Why not a log-size state (the other chart that cannot go ≤ 0): θ = [cx, cy, H, w, h, yaw] in metres is read by every
// channel, the published σ, the replay dumps and the goldens; a log chart changes every trajectory, while the support only acts
// on a step that would leave the domain. Data can still shrink a size towards 0 — only data that brackets it (points on both
// opposite faces) does, and that is a thin object, which is what the estimate should then say.
void CountableBelief::apply_constraints(CountableBeliefState& s) const
{
    s.yaw = std::remainder(s.yaw, 2.0f * static_cast<float>(M_PI));   // wrap to (−π, π]
}

bool CountableBelief::in_support(const CountableBeliefState& s) const
{
    return std::isfinite(s.H) and std::isfinite(s.w) and std::isfinite(s.h) and s.H > 0.0f and s.w > 0.0f and s.h > 0.0f;
}

// ─── Engine hooks: prior cov · process noise (F = I, static) · common-mode ──────────────────────────

Eigen::Matrix<float, 6, 1> CountableBelief::prior_cov_diag() const
{
    const float pp = params_.prior_pos_std       * params_.prior_pos_std;
    const float hh = params_.height_prior_var();                                 // H: BROAD (data-driven); OF1: + σ_b² resting
    const float wd = params_.prior_footprint_std * params_.prior_footprint_std;  // w: TIGHT
    const float dd = params_.depth_std() * params_.depth_std();                  // h(depth): the footprint's unless declared
    const float yy = params_.prior_yaw_std       * params_.prior_yaw_std;
    return (Eigen::Matrix<float, 6, 1>() << pp, pp, hh, wd, dd, yy).finished();   // [cx,cy,H,w,h,yaw]
}

Eigen::Matrix<float, 6, 1> CountableBelief::configured_process_noise() const
{
    const float qm = params_.process_std_m   * params_.process_std_m;
    const float qy = params_.process_std_yaw * params_.process_std_yaw;
    return (Eigen::Matrix<float, 6, 1>() << qm, qm, qm, qm, qm, qy).finished();
}

Eigen::Matrix<float, 6, 1> CountableBelief::process_noise_diag() const
{
    // Persistent path: the engine owns Q (its volatility learns from the EM statistic of each update, F1.2).
    if (params_.persistent) return with_engine([&](const auto& e) { return e.process_noise(model_of(e)); });
    const Eigen::Matrix<float, 6, 1> q0 = configured_process_noise();
    // Q = exp(ω) once volatility is inferred. Until the first measured cycle ω is unset and we return the
    // configured constant, so a belief that never updates behaves exactly as before.
    if (not params_.volatility_infer or not omega_init_)
        return q0;
    Eigen::Matrix<float, 6, 1> q;
    for (int i = 0; i < 6; ++i) q(i) = std::exp(omega_(i));
    return q;
}

// ─── Inferred volatility: the HISTORY stage (MODEL_HISTORY.md §3) ────────────────────────────────
//
// Generative statement: between frames the state takes a step θ_t = θ_{t−1} + w, w ~ N(0, Q), and Q is not
// known — it is a property of THIS object (a bed bolted to a wall vs a chair someone keeps moving). Infer
// ω = log Q by gradient ascent on the log-evidence of the observed step, regularised by a hyperprior:
//
//     ω_i ← ω_i + lr · [ ½·( δθ_i²·e^{−ω_i} − 1 )  −  (ω_i − ω₀_i)/σ_ω² ]
//
// The bracket is exactly d/dω log N(δθ_i; 0, e^{ω_i}) plus the hyperprior pull. Consistent observation makes
// δθ² small relative to e^ω, the first term goes negative, ω falls, and BOTH failure modes of a constant Q
// are repaired at once: retention τ = Σ/e^ω grows, and the precision floor (e^ω/i)^¼ drops. A bed that is
// actually shoved produces a large δθ², the term flips positive, ω climbs and the model adapts within
// seconds — stiffness is never a lock, and the (ω−ω₀)/σ_ω² term guarantees recoverability structurally
// rather than by a clamp.
//
// ★DEVIATION FROM THE DOC, deliberate: MODEL_HISTORY.md §3 writes the surprise as δθᵀΣ⁻¹δθ (dimensionless)
// while multiplying it by e^{−ω} (units 1/θ²). That is dimensionally inconsistent — the quantity whose
// variance is being inferred is the STEP itself, so the per-DOF squared step δθ_i² (m², rad²) is what pairs
// with e^{−ω_i}. With the group reduced to one DOF, k/2 becomes the ½ above. Same behaviour, correct units.
void CountableBelief::update_volatility(const Eigen::Matrix<float, 6, 1>& dtheta, float q_scale)
{
    if (not params_.volatility_infer)
        return;
    if (not omega_init_)   // seed at the configured constant: experience starts from the species prior
    {
        const float qm = params_.process_std_m   * params_.process_std_m;
        const float qy = params_.process_std_yaw * params_.process_std_yaw;
        for (int i = 0; i < 6; ++i) omega0_(i) = std::log(std::max(1e-12f, (i == 5) ? qy : qm));
        omega_ = omega0_;
        vol_n_ = 0.0f;
        for (int i = 0; i < 6; ++i) vol_s_(i) = 0.0f;
        omega_init_ = true;
    }
    // ★CONJUGATE running estimate, NOT a gradient step. The gradient form
    //       ω ← ω + lr·[½(δθ²·e^{−ω} − 1) − (ω−ω₀)/σ²]
    // is UNBOUNDED ABOVE: e^{−ω} ≈ 40000 at the configured Q, so a single 0.5 m correction gives a gradient of
    // 5000 and one lr=0.02 step moves ω by +100 — past the ~88 where float exp() overflows. Live consequence
    // (etc/ai2_log.csv 20:27): a birth at 0.48 m produced ω_yaw = 300.6, so Q = exp(300) = inf, Σ went inf then
    // 0 through the inverse, the Mahalanobis association gate collapsed, NO mask could associate ever again
    // (npts = 0 in 943 of 946 cycles), and the instance froze forever at its garbage birth state
    // (w = 0.126, yaw = −102°) — a self-sealing zombie. See [[inferred-volatility-history-stage]].
    //
    // The variance of a Gaussian step has a conjugate posterior whose mean is a WEIGHTED AVERAGE of the prior
    // and the observed squared steps, so Q can never leave [min, max] of what has actually been seen:
    //
    //     n ← λ·n + 1 ,  S ← λ·S + δθ² ,  Q = (n₀·Q₀ + S) / (n₀ + n)
    //
    // λ < 1 gives a finite memory, which is what lets ω RISE again when the object genuinely moves; n₀ is the
    // hyperprior's strength in pseudo-observations, doing the job the (ω−ω₀)/σ² pull-back did. No learning
    // rate, no exponent to overflow, and recoverability is structural exactly as before.
    // ET1: λ per predict period (a time constant τ ≈ T₀/(1 − λ) ≈ 20 s at T₀ = 0.1 s; ⚠ 0.995 was a hand choice). The step δθ
    // spans k = q_scale periods, so δθ² estimates k·Q: the interval adds k to n and δθ² to S (Q = S/n stays per period), and the
    // memory decays by λ^k. k = 1 is BASE bit for bit; k = 0 (no time passed) teaches nothing.
    constexpr float kLambda = 0.995f;
    if (not (q_scale > 0.0f)) return;
    const float lam_k = q_scale == 1.0f ? kLambda : std::pow(kLambda, q_scale);
    const float n0 = 1.0f / std::max(1e-3f, params_.volatility_sigma * params_.volatility_sigma);
    vol_n_ = lam_k * vol_n_ + q_scale;
    for (int i = 0; i < 6; ++i)
    {
        const float d2 = dtheta(i) * dtheta(i);
        if (not std::isfinite(d2)) continue;                       // never let a bad frame poison the estimate
        vol_s_(i) = lam_k * vol_s_(i) + d2;
        const float q0 = std::exp(omega0_(i));
        const float q  = (n0 * q0 + vol_s_(i)) / (n0 + vol_n_);    // bounded by construction
        omega_(i) = std::clamp(std::log(std::max(1e-12f, q)), params_.volatility_omega_min, 4.0f);
    }
}

Eigen::Matrix<float, 6, 1> CountableBelief::log_volatility() const
{
    if (params_.persistent) return with_engine([&](const auto& e) { return Eigen::Matrix<float, 6, 1>(e.log_volatility(model_of(e)).template cast<float>()); });
    return omega_;
}

// τ = Σ_ii / Q_ii frames: how many predict-only frames double this DOF's variance — "how long it remembers".
Eigen::Matrix<float, 6, 1> CountableBelief::retention_frames() const
{
    const Eigen::Matrix<float, 6, 1> q = process_noise_diag();
    Eigen::Matrix<float, 6, 1> tau;
    // q = 0 (no motion at all for that DOF) ⇒ the variance never doubles: τ = +inf, not 0 (F1 round 6)
    for (int i = 0; i < 6; ++i) tau(i) = q(i) > 0.0f ? Sigma_(i, i) / q(i) : std::numeric_limits<float>::infinity();
    return tau;
}

// Inverse of the per-frame common-mode covariance Σc (diagonal): position (cx,cy) = config floor + pose-
// chain/range/motion; size (H,w,h) = config std + range/motion; yaw = config std + range/grazing/motion.
// Marginalising this SHARED error (Woodbury in the engine) makes the frame's information SATURATE at Σc.
Eigen::Matrix<float, 6, 1> CountableBelief::common_mode_inv_diag(const CountableFrame& frame) const
{
    const float p2 = params_.common_mode_pos_std  * params_.common_mode_pos_std;
    const float s2 = params_.common_mode_size_std * params_.common_mode_size_std;
    const float y2 = params_.common_mode_yaw_std  * params_.common_mode_yaw_std;
    const float cs = std::max(0.0f, frame.chain_cov_size);
    const float inv_x = 1.0f / std::max(1e-9f, p2 + std::max(0.0f, frame.chain_cov_xx));
    const float inv_y = 1.0f / std::max(1e-9f, p2 + std::max(0.0f, frame.chain_cov_yy));
    const float inv_s = 1.0f / std::max(1e-9f, s2 + cs);
    const float inv_yaw = 1.0f / std::max(1e-9f, y2 + std::max(0.0f, frame.chain_cov_yaw));
    return (Eigen::Matrix<float, 6, 1>() << inv_x, inv_y, inv_s, inv_s, inv_s, inv_yaw).finished();
}

// ─── Back face + wall-flush structural factor (ported from cabinet_concept; WD3: the wall-parallel part retired) ──────────

// Centre of the BACK face: (cx,cy) + (h/2)·R(yaw)·ŷ. WF1 (owner 12-06): the back is the state's local +Y face, always — the face
// the birth attached (R(yaw)·ŷ = −n of its wall, countable_birth_footprint.h) and the one opposite the mode prior's front (local −Y,
// door_clearance_logprior). It used to be whichever depth face pointed away from room_interior_, the polygon's VERTEX MEAN: outside
// the room's body in an L-shaped room, and on the wrong side of a box born between the mean and a wall (bed_18, P04: the birth put
// the back on the door wall, the belief took the opposite face and staged the north wall, task-RC1-report A.5). Which face is
// toward a wall is now the state's (the four-face mode prior turns it), not a recomputation from the room.
Eigen::Vector2f CountableBelief::back_centre(const CountableBeliefState& s) const
{
    const Eigen::Vector2f c(s.cx, s.cy);
    const Eigen::Vector2f depth_axis(-std::sin(s.yaw), std::cos(s.yaw));   // local +Y (the depth h axis): the back
    return c + 0.5f * s.h * depth_axis;
}

// Posterior weight of the "flush against this wall" component (the flush term; WD3: the parallel term it once shared is retired). With a
// Gaussian on the back-face-to-wall gap, the flush component's posterior weight is exp(−(gap/reach)²), so
// marginalising the discrete {flush, free-standing} component multiplies the factor precision by exactly it —
// a continuous covariance, not a proximity gate. Fades to ~0 for a genuine mid-room bed (depth stays wide).
// Two-sided fraction for one footprint axis: an extent is IDENTIFIABLE only when the cloud spans it.
// Lifted out of accumulate_extra 2026-08-13 so the WALL factor can ask the same question — asking it twice,
// in two places, is how the two drift apart.
float CountableBelief::two_sided_along(const CountableBeliefState& s, const CountableFrame& f, bool along_x) const
{
            if (params_.depth_unobs_precision <= 0.0f or f.points.size() <= 8)
                return 1.0f;                       // feature off / too few points ⇒ claim nothing, add no boost
            return two_sided_fraction(s, f, along_x);
}

float CountableBelief::two_sided_fraction(const CountableBeliefState& s, const CountableFrame& f, bool along_x) const
{
            const float c = std::cos(-s.yaw), sn = std::sin(-s.yaw);
            const float delta = params_.depth_obs_band_m;
            const float half_cross = 0.5f * (along_x ? s.h : s.w);   // the OTHER axis: the spanning core
            int nplus = 0, nminus = 0;
            for (const auto& q : f.points)
            {
                const float px = q.x() - s.cx, py = q.y() - s.cy;
                const float lx = px * c - py * sn, ly = px * sn + py * c;
                const float along = along_x ? lx : ly;               // the axis being tested
                const float cross = along_x ? ly : lx;               // must lie within the spanning core
                if (std::abs(cross) > half_cross + delta) continue;  // drop clutter off the side of this face pair
                if (q.z() < params_.span().z0(s.H) or q.z() > s.H + delta) continue;   // the body's band, not floor→top
                // Clearly on one side or the other by a FIXED margin δ (NOT keyed to the current half-extent). A
                // point straddling the centre counts as NEITHER, so a COLLAPSED slab cannot masquerade as
                // "both faces seen" and switch the boost off — that circularity re-collapsed the extent.
                if (along >  delta)      ++nplus;
                else if (along < -delta) ++nminus;
            }
            const int tot = nplus + nminus;
            return (tot > 0) ? (2.0f * std::min(nplus, nminus) / static_cast<float>(tot)) : 0.0f;
        }

// ─── WF1: the attachment MIXTURE {attached to the staged wall, free in the room} (owner 12-06) ─────────────────────────────────────
// The factor itself is common/ai_belief/wall_attachment.h (separable: the wall segment's posterior and the object's back face in, a
// message out); this function only stages its inputs from the frame and the state. The model, restated for this object:
// What WallFlushPrior is. π = P(this object stands against a wall), the class's placement prior (bed 0.9, nightstand 0.9, toilet
// 0.95, hood 1, chair 0.5 = its [prior.placement] p_against_wall, refrigerator 0, table 0 / off). The two hypotheses are densities
// over WHERE the back face is in the room (2-D: along a wall, across it):
//   · attached: one of the room's walls, chosen in proportion to its length (a wall twice as long holds twice the furniture), so the
//     staged wall k has prior π·L_k/P (P the polygon's perimeter); along it the back face lies on the SEGMENT (1/L_k, times S = the
//     share of the back face — width w — on the segment, its ends soft by the corner σ_c, face_support); across it the back stands
//     off the wall by the class's stand-off, N(g; s̄, σ_s²). Together: π · S · N(g; s̄, σ_s²) / P.
//   · not attached to THIS wall: free (1 − π) or attached to another wall (π (1 − L_k/P)), together 1 − π L_k/P, spread over the
//     floor, 1/A (A the polygon's area). ⚠ APPROXIMATION (flagged): the other walls' attachment bands are folded into a uniform
//     density over the floor; staging only the nearest wall makes it the one that matters.
// So r = π S N / P / (π S N / P + (1 − π L_k/P) / A), and the GN's term is −log of the mixture (energy) with the responsibility-
// weighted Gaussian's gradient and information (the Gauss–Newton form of a mixture), plus the support's gradient r·∂log S/∂θ
// (along the wall and through the width; S = 0 only by underflow, where r = 0 and the term is skipped).
// Every quantity is the class prior, the stand-off ([prior.attachment]), the room's published outline or the corner stand-in
// σ_c = WallRef::sigma_m (kRoomCornerSigmaStandInM, flagged at its definition). No reach constant, no gate.
//   · The unseen depth is marginalised by the joint, not here: g is the BACK face's gap, back = front + h along the depth axis, and
//     h is a state variable carrying its class prior. Attaching a front-only view whose front face is 0.9 m off the wall needs the
//     depth 0.43 m longer than the class says (12 σ for a chair) — the joint energy refuses it, and at the iterate the
//     responsibility is ~0 (task-RC1-report B.2: a chair 0.9 m out got 400·0.5 /m² from the old gap-free (1 − two_sided)·π term).
//   · r is evaluated AT THE ITERATE, with no JΣJᵀ term: inside the GN θ is already conditioned on this frame's data. The old
//     flush_weight added 2·JΣ̄Jᵀ with Σ̄ the class prior on a first update (σ 0.3 m), which made a 0.6–0.9 m gap look flush (RC1 B.2).
//   · The segment is finite: a 0.6 m wall stub supports an object whose back face lies along it, not one beyond its end (RC1 B.2,
//     edge 11 of P03: the old gap used the infinite line). The back FACE, not its centre: an object half on a wall's end is half
//     supported by it, and the support's slope is set by the face's width, not by the corner's 2 cm σ alone.
//   · The attachment energy is BOUNDED: −log of the mixture never exceeds −log((1 − π L_k/P)/A), so no attachment can buy a few-σ
//     robot-pose error (the chain latent e) to make data fit a wall (RC1 B.2: 36 nats of pull bought e at 3σ).
//   · π = 1 (the hood): "not this wall" is still π(1 − L_k/P) — attached to ANOTHER wall — so a hood staged at the wrong wall is not
//     pinned to it.
// No room outline (a fixture or a pre-CW1 dump that stages only a wall line): no message (round 2, ruling c; see the staging below).
// π = 0 (the refrigerator's class_prior): never attached. Before WF1 a π = 0 class still took the gap's weight two_sided·exp(−gap²/…).
CountableBelief::Attachment CountableBelief::attachment(const CountableBeliefState& s, const CountableFrame& f) const
{
    namespace at = rc::ai::attach;
    Attachment a;
    // K2c: a symmetric class (no front) has no BACK face to stand flush with
    if (params_.symmetric or not f.wall.ok or not (params_.wall_precision > 0.0f)) return a;
    // π: the class's P(against a wall). A class declaring a placement mixture ([prior.placement] p_against_wall, the chair's 0.5)
    // states it there — ONE number for the birth's placement, the mode prior and this factor; any other class through
    // WallFlushPrior ([prior.attachment] flush_prior / class_prior). (The chair's config sets the two equal.)
    at::AttachmentPrior pr;
    pr.pi = double(params_.placement_p_against_wall >= 0.0f ? params_.placement_p_against_wall : params_.wall_flush_prior);
    const bool standoff = params_.wall_standoff_std_m > 0.0f;
    pr.standoff_mean = standoff ? double(params_.wall_standoff_m) : 0.0;
    pr.standoff_std = standoff ? double(params_.wall_standoff_std_m) : 1.0 / std::sqrt(double(params_.wall_precision));
    // (a) the staged wall's segment: the outline edge's endpoints moved onto the staged line (the line the wall latent δ is referred
    // to — its offset uncertainty is the engine's latent, offset_in_state), each with the corner stand-in σ (WallRef::sigma_m, flagged
    // at its definition) isotropic, and the room's extent (area, perimeter) from the same outline.
    // WF1 round 2 (ruling c): NO OUTLINE ⇒ NO MESSAGE. The factor is bounded only by the room it is told about; a frame that stages a
    // wall line without the outline it came from (a fixture, a dump recorded before CW1) has no room, so nothing is attached. Live
    // stages the two together (CountableFitter::stage_room); replays of older dumps take `replay --outline`. Round 1's "square room on
    // the staged wall" stand-in (A = L²) is removed. The same with an edge index outside the outline (no segment).
    const std::size_t np = f.room_polygon.size();
    if (np < 3 or f.wall.edge < 0 or std::size_t(f.wall.edge) >= np) return a;
    at::WallSegment w;
    const Eigen::Vector2d n = f.wall.n.cast<double>(), p0 = f.wall.p.cast<double>();
    const double var_end = double(f.wall.sigma_m) * double(f.wall.sigma_m);
    w.n = n; w.cov_a = w.cov_b = var_end * Eigen::Matrix2d::Identity(); w.offset_in_state = true;
    at::RoomExtent room;
    {
        double area2 = 0.0, perim = 0.0;
        for (std::size_t k = 0; k < np; ++k)
        {
            const Eigen::Vector2d q0 = f.room_polygon[k].cast<double>(), q1 = f.room_polygon[(k + 1) % np].cast<double>();
            area2 += q0.x() * q1.y() - q1.x() * q0.y();
            perim += (q1 - q0).norm();
        }
        room.area = 0.5 * std::abs(area2); room.perimeter = perim;
        const Eigen::Vector2d e0 = f.room_polygon[std::size_t(f.wall.edge)].cast<double>();
        const Eigen::Vector2d e1 = f.room_polygon[(std::size_t(f.wall.edge) + 1) % np].cast<double>();
        w.a = e0 - (e0 - p0).dot(n) * n;
        w.b = e1 - (e1 - p0).dot(n) * n;
    }
    // (b) the object's back-face centre (the state's +Y face) and its Jacobian in θ = (cx, cy, H, w, h, yaw), exact
    at::ObjectBack ob;
    ob.p = back_centre(s).cast<double>();
    const double sy = std::sin(double(s.yaw)), cy = std::cos(double(s.yaw)), hh = 0.5 * double(s.h);
    ob.J = Eigen::MatrixXd::Zero(2, 6);
    ob.J(0, 0) = 1.0; ob.J(1, 1) = 1.0;
    ob.J(0, 4) = -0.5 * sy; ob.J(1, 4) = 0.5 * cy;
    ob.J(0, 5) = -hh * cy;  ob.J(1, 5) = -hh * sy;
    ob.width = double(s.w);                                  // the back face's width: the state's w (index 3)
    ob.Jw = Eigen::RowVectorXd::Zero(6); ob.Jw(3) = 1.0;
    {   // round 2 (I-D) / round 3 (re-review N1): the gap's variance under everything but this factor, in the coordinate the factor
        // measures: the covariance of θ + B_w b under the REST of the entering update — P̄ and every channel but this one (round 4,
        // re-review 3 N2: the data-conditioned rest, not P̄'s); the wall latent δ, φ and their cross terms included; set for the report's
        // build only. Elsewhere (the GN steps, the mode prior, the tests; their energy and gradient do not read it): the predicted θθ Σ.
        const Eigen::RowVectorXd Jg = n.transpose() * ob.J;
        const Eigen::Matrix<double, 6, 6> Sv = has_wall_chan_cov_ ? wall_chan_cov_ : Eigen::Matrix<double, 6, 6>(Sigma_.cast<double>());
        ob.var_gap_rest = (Jg * Sv * Jg.transpose())(0, 0);
    }
    const at::Message m = at::message(w, room, pr, ob);
    a.r = m.r; a.energy = m.energy; a.res = m.res; a.var = m.var; a.S = m.S;
    a.grad = m.grad.cast<float>();
    a.hess = m.hess.cast<float>();
    a.hess_report = m.hess_report.cast<float>();
    return a;
}

float CountableBelief::flush_posterior(const CountableBeliefState& s, const CountableFrame& f) const
{
    return float(attachment(s, f).r);
}

// The depth hand-over weight: how much of the per-frame unobserved-depth boost (depth_unobs_precision) the footprint prior hands to
// the wall (accumulate_footprint) and the legacy flush factor's boost share (accumulate_wall). ⚠ KEPT AT BASE'S FORM ON PURPOSE (WF1,
// flagged): two_sided·exp(−gap²/(reach² + 2JΣJᵀ)) + (1 − two_sided)·π. Handing the boost over with the attachment factor's r was
// tried and measured in-sample (S01–S12 counterfactual replay): r → 1 on a front-only view of a flush bed removes the per-frame depth
// pin while the wall's own information entered ONCE (persistent path), so the depth floated (S02 bed_3: h 2.09 → 2.64 m over 120
// updates). The per-frame boost is itself a re-counted prior on the persistent path; it should be re-derived with the hand-over, not
// patched here — an open item, not a fix. Not the wall prior: that is the attachment factor alone (accumulate_wall_prior).
float CountableBelief::depth_handover_weight(const CountableBeliefState& s, const CountableFrame& f) const
{
    if (params_.symmetric or not f.wall.ok) return 0.0f;
    const float two_sided = two_sided_along(s, f, false);
    const WallTerms wt = wall_terms(s, f.wall, /*clamp*/ false);
    const float var_gap = std::max(0.0f, wt.Jg.dot(Sigma_ * wt.Jg));
    const float reach = std::max(1e-3f, params_.wall_reach_m);
    const float fw = std::exp(-wt.gap * wt.gap / (reach * reach + 2.0f * var_gap));
    return two_sided * fw + (1.0f - two_sided) * std::clamp(params_.wall_flush_prior, 0.0f, 1.0f);
}

// ─── The back face against a staged wall: ONE source for every wall term (F1 round 6.4, review I3) ─────────────────────────────
// gap = (back_centre − wall.p)·n (> 0 on the room side) and its central finite-difference Jacobian in θ (fd_eps), slope-clamped at
// jac_slope_clamp when `clamp` (the GN terms; flush_weight takes the raw slope). Used by flush_weight, accumulate_wall (legacy),
// accumulate_no_cross (legacy) and accumulate_wall_prior (the wall latent's priors), which each carried their own copy.
// ★WD3 (owner 2026-12-04, "Remove it"). The wall-PARALLEL yaw term that lived here (par = (u_x·n)(u_x·t) = ½ sin 2α at
// λ_par = (L/σ_wall)², and sin α before the 12-03 ruling) is retired, on the MODEL argument: its σ, σ_wall/L, is the wall-CORNER
// error divided by the wall's length — a statement about how well the room knows the wall's direction, not about how furniture
// is aligned to walls. As a yaw prior it was a second, unsourced alignment prior on top of the class's room-axis prior (¼ sin 4Δ,
// [prior.alignment]), ~300× tighter. The class's alignment spread is ONE prior and must carry a source (each class manifest's
// [prior.alignment] source; today every one is flagged "uncited convention"). Yaw relative to the room is now that room-axis prior
// alone; which face is toward the wall is the four-face mode prior's (door_clearance_logprior); the wall itself still enters through
// the stand-off and the containment.
float CountableBelief::wall_gap(const CountableBeliefState& st, const WallRef& w) const { return (back_centre(st) - w.p).dot(w.n); }
CountableBelief::WallTerms CountableBelief::wall_terms(const CountableBeliefState& s, const WallRef& w, bool clamp) const
{
    WallTerms t;
    t.gap = wall_gap(s, w);
    const float eps = params_.fd_eps;
    const float g   = params_.jac_slope_clamp;
    const Eigen::Matrix<float, 6, 1> v = s.vec();
    for (int k = 0; k < 6; ++k)
    {
        Eigen::Matrix<float, 6, 1> vp = v, vm = v;
        vp(k) += eps; vm(k) -= eps;
        const auto sp = CountableBeliefState::from_vec(vp), sm = CountableBeliefState::from_vec(vm);
        const float jg = (wall_gap(sp, w) - wall_gap(sm, w)) / (2.0f * eps);
        t.Jg(k) = clamp ? std::clamp(jg, -g, g) : jg;
    }
    return t;
}

// Drive the BACK-face centre onto the nearest wall line (gap→0), scaled by the flush mixture weight, so an island feels ~nothing.
// Finite-difference Jacobians (slope-clamped), mirroring cabinet_concept::accumulate_wall. (WD3: no parallel term any more.)
void CountableBelief::accumulate_wall(const CountableBeliefState& s, const CountableFrame& f,
                                         Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd,
                                         bool base, bool boost, double* E) const
{
    dbg_wall_gap_ = 0.0f; dbg_wall_lambda_ = 0.0f;
    if (not f.wall.ok or params_.wall_precision <= 0.0f) return;

    const float gap = wall_gap(s, f.wall);
    dbg_wall_gap_ = gap;

    // ★WHEN THE DEPTH CANNOT BE SEEN AND A WALL CAN, THE WALL DETERMINES IT. A front-only view leaves the
    // centre and the depth jointly unidentifiable — the data fixes only the FRONT face, one equation in two
    // unknowns — and the response was to pin the depth to its prior at depth_unobs_precision. For a bed
    // that prior is a good 0.60 so the harm is small, but the better second equation is already available:
    // a flush object's BACK FACE IS ON THE WALL and the room model knows where the wall is. Found on
    // hood_concept, where the pinned depth was a nominal guess and the excess went straight through the wall.
    const float depth_unobs = 1.0f - two_sided_along(s, f, false);
    const float wgt = flush_posterior(s, f);
    const float lam_base = 1.0f / (1.0f / params_.wall_precision + f.wall.sigma_m * f.wall.sigma_m);
    // (base, boost) = (true, true) evaluates exactly the historic wgt·(lam_base + boost): the selects change no float op.
    const float lam_flush = wgt * ((base ? lam_base : 0.0f) + (boost ? params_.depth_unobs_precision * depth_unobs : 0.0f));
    dbg_wall_lambda_ = lam_flush;
    if (not(lam_flush > 1e-6f)) return;

    const WallTerms wt = wall_terms(s, f.wall, /*clamp*/ true);
    const Eigen::Matrix<float, 6, 1>& Jg = wt.Jg;
    Id.noalias() += lam_flush * (Jg * Jg.transpose());
    bd.noalias() += -lam_flush * Jg * gap;
    if (E) *E += 0.5 * double(lam_flush) * double(gap) * double(gap);

}

// ─── Extra GN factors: wall-flush + footprint prior + YOLO-independent LiDAR first-hit range ─────────

void CountableBelief::accumulate_extra(const CountableBeliefState& s, const CountableFrame& f,
                                          Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd) const
{
    // (1) Wall-flush structural term (supplies the missing back-face/depth information; WD3: no parallel term).
    //     It is the class's FURNITURE prior ("a bed stands against a wall", π_flush), not data: in the likelihood-only
    //     size summary (size_prior_off_) it contributes nothing, or it re-adds the depth pin through lam_flush
    //     (depth_unobs_precision·depth_unobs) and the π_flush fallback of flush_posterior, and the summary's depth
    //     becomes the front-to-wall distance (final review C2, 2026-11-14).
    // A LiDAR-only frame (f.lidar_only) skips every Gaussian class anchor — flush, room axis, (2) footprint, (2a)
    // height: the predicted belief already contains them, and re-adding them each frame counts the prior as a measurement
    // (spec lidar-measures §7b, C1 = A). The one-sided constraints (2b), (2c) and the rays stay: zero unless violated.
    // This is the FLAG-OFF path (params.persistent = false); the persistent path routes the same blocks to its channels in
    // accumulate_channels. Order of the blocks is the historic one (the golden trajectory is bit-exact).
    if (not size_prior_off_ and not f.lidar_only)
        accumulate_wall(s, f, Id, bd);
    if (not f.lidar_only)
        accumulate_room_axis(s, f, Id, bd);
    if (not size_prior_off_ and not f.lidar_only)
        accumulate_footprint(s, f, Id, bd, true);
    if (not size_prior_off_ and not f.lidar_only)
        accumulate_height(s, Id, bd);
    accumulate_top(s, f, Id, bd);
    accumulate_short_height(s, Id, bd);
    accumulate_no_cross(s, f, Id, bd);
    accumulate_rays(s, f, Id, bd);
}

// ROOM-AXIS ALIGNMENT (furniture prior): furniture is aligned with the room's axes whether or not it touches
// a wall. room_axis_quarter: ½·sin(2Δ) vanishes at every multiple of 90°, so the four yaws a box can take on the room grid are
// equally good and the front/back (and width/depth) decision stays with the data and the clearance prior. Its energy ⅛λ·sin²(2Δ) is
// LARGEST at 45°. Flag off (the frozen engine): ¼·sin(4Δ), zero at 45°
// too, so a diagonal box is as good as an aligned one (Fable rethink 2026-12-21 §1.5).
void CountableBelief::accumulate_room_axis(const CountableBeliefState& s, const CountableFrame& f,
                                           Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd, double* E) const
{
    if (f.room_axis_ok and params_.room_axis_std > 0.0f)
    {
        const float dlt = s.yaw - f.room_axis;
        const bool  q   = params_.room_axis_quarter;
        const float r   = q ? 0.5f * std::sin(2.0f * dlt) : 0.25f * std::sin(4.0f * dlt);
        const float dr  = q ? std::cos(2.0f * dlt) : std::cos(4.0f * dlt);                 // ∂r/∂yaw
        const float lam = 1.0f / (params_.room_axis_std * params_.room_axis_std);
        Id(5, 5) += lam * dr * dr;
        bd(5)    += -lam * dr * r;
        if (E) *E += 0.5 * double(lam) * double(r) * double(r);
    }
}

// (2) FOOTPRINT prior: a TIGHT Gaussian pulling w → prior_footprint_m and h(depth) → prior_footprint_m
//     (a standard bed footprint ≈ 0.60×0.60 is very consistent), precision λ_wd = 1/prior_footprint_std².
//     H (index 2) is anchored separately (2a) — the top-of-box float needs a static anchor too.
//     anchor = false keeps only the depth_unobs_precision boost (the persistent path: the class Gaussian is Σ₀, counted once).
void CountableBelief::accumulate_footprint(const CountableBeliefState& s, const CountableFrame& f,
                                           Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd, bool anchor,
                                           double* E) const
{
    if (params_.prior_footprint_std > 0.0f and not size_prior_off_)
    {
        const float lam_wd = anchor ? 1.0f / (params_.prior_footprint_std * params_.prior_footprint_std) : 0.0f;
        const float lam_dd = anchor ? 1.0f / (params_.depth_std() * params_.depth_std()) : 0.0f;   // the depth's own, if declared
        // An extent is IDENTIFIABLE only when the cloud spans it — points on BOTH opposing faces, which is what
        // separates the extent from the centre. A one-face view puts points on a single face and its many points
        // still drag that extent outward (the size common-mode caps σ, not the mean), so the footprint prior must
        // PREVAIL absent two-face evidence: grow its precision by depth_unobs_precision·(1 − two_sided).
        //
        // ★This is now computed PER FOOTPRINT AXIS. It used to be hard-wired to the depth axis (h/local-Y) only,
        // which silently assumed the robot always approaches the FRONT. Approach from the SIDE and the roles swap:
        // the ±Y faces are the ones being seen, so h reads as two-sided and its boost correctly switches off —
        // while w, now the unobserved axis, had NO protection at all and inflated freely. Live: the robot came in
        // from the side and w grew to 1.414 m against a 0.60 prior, which the identity LLR then scored at −15.5,
        // and the bed filter removed a real bed for being the wrong shape. Which axis is unobservable is a
        // property of the VIEWPOINT, not of the model's axis labelling. See [[bed-unobserved-axis-prior]].
        const auto two_sided_along = [&](bool along_x) -> float
        { return this->two_sided_along(s, f, along_x); };
        // ★THE PRECISION IS CONSERVED AND MOVES ONLY AS FAR AS THE WALL TAKES IT (see accumulate_wall).
        // Handing it over whenever a wall merely EXISTS would be a bug here: a mid-room bed has a small
        // flush posterior, so the depth pin would be removed without the wall replacing it and the depth
        // would float on lam_wd alone. It moves in proportion to that posterior — continuously, and to
        // nothing at all when the bed is genuinely free-standing.
        const float depth_unobs = 1.0f - this->two_sided_along(s, f, false);
        const float w_flush     = depth_handover_weight(s, f);        // 0 when no wall is staged (WF1: BASE's form, flagged)
        // A side the person has stated (confirm) is not the class's to say any more: its pull would be read as evidence against the answer.
        const float lam_w = confirmed(3) ? 0.0f : lam_wd + params_.depth_unobs_precision * (1.0f - two_sided_along(true));
        const float lam_h = confirmed(4) ? 0.0f : lam_dd + params_.depth_unobs_precision * depth_unobs * (1.0f - w_flush);
        Id(3, 3) += lam_w;  bd(3) += lam_w * (params_.prior_footprint_m - s.w);   // w      (index 3)
        Id(4, 4) += lam_h;  bd(4) += lam_h * (params_.depth_mean() - s.h);   // h≡depth(index 4)
        if (E)
        {
            const double rw = double(params_.prior_footprint_m - s.w), rh = double(params_.depth_mean() - s.h);
            *E += 0.5 * (double(lam_w) * rw * rw + double(lam_h) * rh * rh);
        }
    }
}

// (2a) HEIGHT anchor (H, index 2): the box TOP is unconstrained-from-above — points at the real bed top
//      (z ≈ 1.9 m) sit on a SIDE face of any TALLER box, so they never pull H down, and prior_cov_diag's broad
//      hh is only the recursive-filter DRIFT allowance, NOT a static anchor. Without this term H random-walks
//      UP (observed: 2.37 m for a 1.9 m cloud) with no restoring force. This is a static Gaussian anchor toward
//      prior_height_m with precision 1/prior_height_std² — the DATA still sets the LOWER bound (points force
//      H ≥ cloud-top), the anchor only prevents float ABOVE it. Broad enough to let a genuinely tall/short
//      bed move when the cloud top demands it, firm enough to stop the runaway.
void CountableBelief::accumulate_height(const CountableBeliefState& s, Eigen::Matrix<float, 6, 6>& Id,
                                        Eigen::Matrix<float, 6, 1>& bd) const
{
    if (params_.prior_height_std > 0.0f)
    {   // OF1 Task 7: the H prior of THIS instance (resting: the own height shifted by the base, its variance + σ_b²)
        const float lam_H = 1.0f / params_.height_prior_var();
        Id(2, 2) += lam_H;  bd(2) += lam_H * (params_.height_prior_mean() - s.H);   // H (index 2)
    }
}

// (2d) TOP TRACKS THE OBSERVED ROBUST CLOUD TOP. The floor-anchored box top is a "free" upper boundary — empty
//      surface above the cloud is unpenalised, so H ratchets up on the over-segmented JUNK TAIL above the bed
//      (a mask whose real top is ~1.93 m still has a few % of points running to ~2.3 m → H floated to 2.37). A
//      soft one-sided cap loses to that tail (its force grows AS H drops and more junk is exposed). Instead pin H
//      FIRMLY to z_top_obs (the p97 top, which sits BELOW the junk tail): a two-sided anchor whose force competes
//      directly with the tail. The data lower-bound (front points force H ≥ real top) keeps it from under-fitting.
//      z_top_obs is data-derived (the observed top), so a firm precision is honest, not a magic height number.
void CountableBelief::accumulate_top(const CountableBeliefState& s, const CountableFrame& f,
                                     Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd, double* E) const
{
    if (f.z_top_obs > 0.0f and params_.top_no_float_precision > 0.0f)
    {
        // GF1: the top is CENSORED with probability c = f.top_censor (the mask touched the image border): the energy is the expected
        // one under that indicator, (1 − c)·½λ(t − H)² two-sided + c·½λ·max(0, t − H)² one-sided (below the visible top is still
        // refuted; above it nothing is known). c = 0 is the old two-sided anchor bit for bit.
        const float c = std::clamp(f.top_censor, 0.0f, 1.0f);
        const float target = f.z_top_obs + params_.top_no_float_margin_m;
        const float lam_tf = params_.top_no_float_precision * (1.0f - c + (target > s.H ? c : 0.0f));   // pull H → observed robust top
        Id(2, 2) += lam_tf;  bd(2) += lam_tf * (target - s.H);
        if (E) *E += 0.5 * double(lam_tf) * double(target - s.H) * double(target - s.H);
    }
}

// (2b) SHORT-HEIGHT prior (the "a 70 cm bed is improbable" term): a ONE-SIDED Gaussian factor that acts
//      ONLY when H < plaus_height_min, pulling H up toward it. Its precision GROWS as H falls further below
//      (λ_h = gain·deficit/soft), so a mildly-short bed is nudged gently and a 70 cm cloud is resisted
//      hard. A plausibly-tall bed (deficit ≤ 0) feels NOTHING. Continuous covariance, not a clamp — the
//      effect is that fitting a short cloud as a bed fights this prior → worse data fit → lower plausibility.
//      A CLASS prior like (2)/(2a), so it is off in the likelihood-only size summary too (size_prior_off_).
//      PERSISTENT θ-ONLY CHANNEL (fixed_precision, spec §7c.6): E = ½·gain·deficit² on violation, λ = gain CONSTANT. The
//      growing λ above carries only half its energy's Hessian, and re-entered every GN iterate on the unsaturated θ-only
//      channel it overshoots (measured: H 0.345 → 0.303 → 0.325 → 0.315 → 0.320); the fixed precision's GN step is exact.
void CountableBelief::accumulate_short_height(const CountableBeliefState& s, Eigen::Matrix<float, 6, 6>& Id,
                                              Eigen::Matrix<float, 6, 1>& bd, bool fixed_precision, double* E) const
{
    if (params_.plaus_height_prior_gain > 0.0f and params_.plaus_height_soft > 1e-4f and not size_prior_off_)
    {
        const float deficit = params_.plaus_height_min - params_.own_height(s.H);   // >0 ⇒ implausibly short (OF1: the body's own height)
        if (deficit > 0.0f)
        {
            const float lam_h = fixed_precision ? params_.plaus_height_prior_gain
                                                : params_.plaus_height_prior_gain * (deficit / params_.plaus_height_soft);
            Id(2, 2) += lam_h;  bd(2) += lam_h * deficit;   // residual = (height_min − H) = deficit ⇒ pull H up (idx 2)
            if (E) *E += 0.5 * double(lam_h) * double(deficit) * double(deficit);
        }
    }
}

// (2c) WALL NO-CROSS (one-sided): the flush term (accumulate_wall) is TWO-SIDED — it drives the back-face gap
//      → 0 but does NOT resist the box being fit CROSSING the wall (back extending PAST it into the wall/
//      exterior), and its flush weight exp(−(gap/reach)²) has decayed to ~0 once the back is well past, so it
//      cannot pull it back. This ONE-SIDED factor (same form as the short-height prior above) resists
//      penetration only: with gap = (back_centre − wall.p)·(inward normal) (>0 inside the room, <0 crossed),
//      residual = min(0, gap − margin) is driven to 0 with a precision that GROWS as the back penetrates
//      further (λ = wall_no_cross_precision · how-far-past). Flush (gap≈0) feels ~nothing; a wall is a hard
//      boundary so it is strong. Continuous (soft), no clamp. Inert when f.wall.ok==false.
//      fixed_precision: NO CALLER since F1.4 (the persistent path's hinge was deleted, ruling 11-24; its containment is CW1's
//      accumulate_containment on the footprint's corners). Kept as written for the record — the 7c.6 θ-only form was: a one-sided Gaussian (censored) factor "the back face is not
//      beyond the wall, as known to σ_wall": E = ½·r²/σ_wall² on violation, λ = 1/f.wall.sigma_m² CONSTANT, exact Hessian
//      λJJᵀ. Its restoring force is linear (k·r, not k·r²) and its Newton step on an active hinge is exact, so no
//      half-Hessian overshoot on the unsaturated channel; zero on the legal side, so re-entering it every sweep cannot push a
//      flush box off its wall. wall_no_cross_precision > 0 stays the on/off switch; f.wall.sigma_m ≤ 0 (no wall std) ⇒ the
//      term is inert (a wall of unknown position std states no precision).
void CountableBelief::accumulate_no_cross(const CountableBeliefState& s, const CountableFrame& f,
                                          Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd,
                                          bool fixed_precision, double* E) const
{
    if (f.wall.ok and params_.wall_no_cross_precision > 0.0f and (not fixed_precision or f.wall.sigma_m > 0.0f))
    {
        const float gap      = wall_gap(s, f.wall);                                     // >0 interior side, <0 crossed the wall
        const float residual = std::min(0.0f, gap - params_.wall_no_cross_margin_m);   // <0 ⇒ crossing (or within margin)
        if (residual < 0.0f)
        {
            const float how_far_past = -residual;                                       // m past the boundary (>0)
            const float lam_nc = fixed_precision ? 1.0f / (f.wall.sigma_m * f.wall.sigma_m)
                                                 : params_.wall_no_cross_precision * how_far_past;   // grows with penetration
            const Eigen::Matrix<float, 6, 1> Jg = wall_terms(s, f.wall, /*clamp*/ true).Jg;
            Id.noalias() += lam_nc * (Jg * Jg.transpose());
            bd.noalias() += -lam_nc * Jg * residual;   // residual<0 ⇒ push the gap UP (back out of the wall)
            if (E) *E += 0.5 * double(lam_nc) * double(residual) * double(residual);
        }
    }
}

// (3) YOLO-independent LiDAR first-hit range factor, once per device ray-set (each own origin).
//     first_crossing (the persistent LiDAR channel, spec §7c.6): a ray hits the box only where it CROSSES it, and the range
//     variance carries the surface std model_sigma_m along the ray, σ_s²/(n̂·u)² (common/ai_belief/lidar_ray_factor.h).
void CountableBelief::accumulate_rays(const CountableBeliefState& s, const CountableFrame& f,
                                      Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd, bool first_crossing) const
{
    // No copy of the ray-set per GN iterate: the first-crossing factor takes σ_s and convexity as arguments. A solid of one box
    // is convex; box ∪ headboard or a union of parts is not, so the convex early exit is off for it.
    const bool convex = n_beam_parts() == 1;
    const auto one = [&](const rc::ai::LidarRays& lr)
    {
        if (first_crossing)
            rc::ai::accumulate_lidar_rays_first_crossing<6>(*this, s, lr, Id, bd, params_.model_sigma_m, convex);
        else
            rc::ai::accumulate_lidar_rays<6>(*this, s, lr, Id, bd);
    };
    one(f.lidar);
    for (const auto& lr : f.lidar_extra)   // extra per-device ray-sets (e.g. low bpearl) — each own origin
        one(lr);
}

// ─── Persistent shared errors + the class prior counted once (spec lidar-measures §7c.1–7c.2) ──────────────────────
// The update itself is the shared engine's (common/ai_belief/persistent_engine.h, shared-engine Task 3): the joint (θ, b), the
// latent predict, the damped GN with Nielsen's λ and the stop rule, the class prior at the class mean with the birth spread,
// the beam channel and GnTrace. What stays here is the countable model behind it (CountableEngineModel) and the cycle around it.

// ── CountableEngineModel: the engine's hooks on one belief ──
float CountableEngineModel::sdf_prim(const Eigen::Vector3f& p, const State& s, int prim) const { return b->sdf_prim(p, s, prim); }
CountableEngineModel::Vec6 CountableEngineModel::sdf_jacobian(const Eigen::Vector3f& p, const State& s, int prim) const
{ return b->sdf_jacobian(p, s, prim); }
std::array<float, 3> CountableEngineModel::responsibilities(const Eigen::Vector3f& p, const State& s, float R) const
{ return b->responsibilities(p, s, R); }
int   CountableEngineModel::n_prims() const { return b->n_prims(); }
CountableEngineModel::OfferContext CountableEngineModel::offer_context(const Frame& f) const
{
    return {f.wall, f.room_axis_ok, f.room_axis, f.z_top_obs, f.chain_cov_xx, f.chain_cov_yy, f.chain_cov_yaw, f.chain_cov_size};
}
CountableFrame CountableEngineModel::offer_frame(const OfferContext& c) const
{
    CountableFrame f;
    f.wall = c.wall;
    f.room_axis_ok = c.room_axis_ok;
    f.room_axis = c.room_axis;
    f.z_top_obs = c.z_top_obs;
    f.chain_cov_xx = c.chain_cov_xx; f.chain_cov_yy = c.chain_cov_yy; f.chain_cov_yaw = c.chain_cov_yaw; f.chain_cov_size = c.chain_cov_size;
    return f;
}
void CountableEngineModel::offer_look(Frame& f, std::span<const Eigen::Vector3f> pts, std::span<const float> R) const
{
    f.points.assign(pts.begin(), pts.end());
    f.R.assign(R.begin(), R.end());
    f.lidar_only = pts.empty();
}
float CountableEngineModel::standing_point_variance(float range_m) const
{
    const auto& P = b->params_;
    const float lat = P.range_noise_lat_per_m * range_m;
    return P.sigma_base_m * P.sigma_base_m + lat * lat;
}
float CountableEngineModel::sigma2()  const { return b->sigma2(); }

// One point's −log of the mixture (box + clutter + wall), in double from the float SDF. Its gradient is Σ r_box·(d/R)·∇d — the
// EM identity, so the responsibilities need not be held fixed.
double CountableEngineModel::point_energy(const Eigen::Vector3f& p, const State& s, float R) const
{
    if (b->view_origin_) return b->point_mix_.point_energy(b->params_, p, R, LogTerm{b->camera_log_box(p, s, R)});   // EC1: the soft-silhouette box term (CountableBelief::sdf_prim)
    return b->point_mix_.point_energy(b->params_, p, R, SdfTerm{b->sdf_compound(p, s)});
}

// CAMERA, beside the points: (2d) top and the footprint's depth_unobs_precision share (§7c.1: a class-mean pull counted per
// frame, counted once while parked through b_cam).
// Plan rev 2 F1.5 asked for BOTH depth_unobs boosts to go on the persistent path (free-space rays to replace them, G2). Replayed
// on objects_replay1 they split:
//   - the WALL boost (wgt·depth_unobs_precision·depth_unobs on the back-face gap) is dropped: without it the bed's cy moves
//     3.018 → 3.041 (truth 3.074) and the nightstands move ≤ 2.8 cm;
//   - the FOOTPRINT share is KEPT: without it nothing holds an unobserved extent on this data — nightstand_2 w/h 0.50/0.51 →
//     0.71/0.26 (truth 0.505/0.509), nightstand_3 w 1.01 → 1.49, and the bed's joint P goes non-positive at update 117
//     (sanitize, then a divergence the live step bound would have to catch). The rays do not replace it here; dropping it needs
//     the free-space term to carry that information first (and the joint-covariance degeneracy understood).
// The legacy path keeps both.
bool CountableEngineModel::camera_points_off(const Frame& f) const
{
    return b->params_.face_observations and f.complement.has_value() and f.complement->ok();
}

rc::vis::Camera CountableBelief::labeller_camera(const CountableFrame& f, const rc::face::Input& in) const
{
    const auto& cm = *f.complement;
    // step 3: which planes this frame can measure, rendered from the model at the iterate (image border + occluders)
    rc::vis::Camera vc;
    vc.origin = cm.origin.cast<double>();
    vc.project = cm.project;
    vc.cols = cm.source.cols; vc.rows = cm.source.rows;
    vc.f_px = cm.f_px; vc.stride_px = cm.stride_px;
    vc.touch = in.touch;
    vc.sigma_px = [&cm](double depth)
    { return double(rc::projection_sigma_px(cm.f_px, float(std::max(1e-3, depth)), cm.sigma_range_m, cm.sigma_chain_m, cm.mot_pos_var_m2, cm.stride_px)); };
    vc.point_var = [s2 = double(in.sigma2)](double) { return s2; };   // the per-point variance (the face term's R̄ default)
    vc.occluders = params_.face_occlusion ? &cm.occluders : nullptr;   // off by default: no P(wall solid) yet (countable_visible_part.h)
    vc.signed_px = [&cm](double c, double r) { return double(cm.signed_px(float(c), float(r))); };
    vc.eps = cm.eps;
    vc.openings = &cm.openings;
    vc.resolved = params_.face_resolved;
    return vc;
}

void CountableBelief::accumulate_faces(const CountableBeliefState& s, const CountableFrame& f, Eigen::Matrix<float, 6, 6>& Id,
                                       Eigen::Matrix<float, 6, 1>& bd, double* E) const
{
    const auto& cm = *f.complement;
    rc::face::Input in;
    in.points = &f.points;
    in.R = &f.R;
    in.sigma2 = sigma2();
    in.cam = cm.origin;
    in.pixel_sigma_over_f = params_.pixel_sigma_over_f;
    in.q = 0.25f * params_.clutter_frac;   // the clutter prior's share beyond ONE of the four sides (countable_face_obs.h, stated)
    const auto& S = covariance();          // the engine's mirror: the predicted P̄ during the update's linearisations
    in.sigma_yaw = std::sqrt(std::max(1e-8f, S(5, 5)));
    in.sigma_H = std::sqrt(std::max(1e-8f, S(2, 2)));
    in.project = cm.project;
    in.cols = cm.source.cols; in.rows = cm.source.rows;
    in.stride_px = cm.stride_px; in.f_px = cm.f_px;
    in.touch = rc::face::border_touch(cm.source.mask_pixels, cm.source.cols, cm.source.rows, cm.stride_px);
    const rc::vis::Camera vc = labeller_camera(f, in);
    const rc::vis::Uncertainty vu{double(in.sigma_yaw), double(in.sigma_H)};
    const auto span = params_.span();
    in.measured = [&](float cx, float cy, float H, float w, float h, float yaw)
    {
        const double z0 = span.z0(double(H));
        return rc::vis::visible_part({cx, cy, z0, double(H) - z0, w, h, yaw}, vc, vu).measured;
    };
    rc::face::Diag dg;
    rc::face::accumulate(in, s.cx, s.cy, s.H, s.w, s.h, s.yaw, Id, bd, E, &dg);
    last_face_diag_ = {dg.e, dg.r, dg.m, dg.sigma, {0.5 * s.w, 0.5 * s.w, 0.5 * s.h, 0.5 * s.h}, dg.v_top, cm.origin, f.points.size()};
}

// ─── LiDAR face observations (LIKELIHOOD.md §3.2; spec 2026-12-20-lidar-face-observations-design.md §4) ────────────────────────
// The unfloored label of each staged ray. beam.q when the fitter staged it; an older dump has only m_i = ε + (1 − 2ε) q_i, which
// inverts exactly (the max(0, ·) only absorbs float rounding of an m_i that sat at the floor ε).
std::vector<double> CountableBelief::lidar_q(const CountableFrame& f) const
{
    const auto n = f.beam.endpoints.size();
    if (n > 0 and f.beam.q.size() == n) return f.beam.q;
    const double eps = f.mask_error_rate;
    if (n == 0 or f.beam.m.size() != n or not (eps > 0.0 and eps < 0.5)) return {};
    std::vector<double> q(n);
    for (std::size_t i = 0; i < n; ++i) q[i] = std::max(0.0, (f.beam.m[i] - eps) / (1.0 - 2.0 * eps));
    return q;
}

bool CountableBelief::lidar_faces_apply(const CountableFrame& f) const
{
    if (not params_.lidar_face_observations or f.beam.endpoints.empty() or not (f.beam.q_sum > 0.0)) return false;
    if (not f.lidar_sensor.ok())
    {   // reported once: the beam term is used for this frame (and every frame without a SensorModel)
        if (not lidar_faces_no_sensor_logged_)
            std::fprintf(stderr, "LiDAR faces requested but no SensorModel on the frame: the beam term is used\n");
        lidar_faces_no_sensor_logged_ = true;
        return false;
    }
    // the labels exist (cheap form of "lidar_q(f) non-empty": no allocation, this is also the engine's readiness probe)
    const auto n = f.beam.endpoints.size();
    return f.beam.q.size() == n or (f.beam.m.size() == n and f.mask_error_rate > 0.0 and f.mask_error_rate < 0.5);
}

std::vector<double> CountableBelief::lidar_member_weights(const CountableFrame& f) const
{
    const std::vector<double> q = lidar_q(f);
    if (lidar_weights_are_q_for_test_) return q;
    const auto& bm = f.beam;
    const std::size_t n = q.size();
    std::vector<double> w(n, 0.0);
    if (n != bm.endpoints.size()) return w;
    // the box ENVELOPE as one part at the predicted state (the engine holds state_ / Sigma_ at the prediction for the whole update)
    const CountableBeliefState& s0 = state_;
    const auto span = params_.span();
    const std::array<rc::ai::beam::BeamPart, 1> env{rc::ai::parts::envelope_beam_part(s0.cx, s0.cy, s0.H, s0.w, s0.h, s0.yaw, span)};
    const Eigen::Matrix<float, 6, 6>& S = covariance();
    const double eps_fd = params_.fd_eps, s2 = double(params_.model_sigma_m) * double(params_.model_sigma_m);
    const double eps = f.mask_error_rate;
    rc::ai::beam::MemberScratch W;
    for (std::size_t i = 0; i < n; ++i)
    {
        const double m = (1.0 - eps) * q[i];
        if (not (m > 0.0)) continue;   // q = 0 weighs exactly 0
        // J_i = ∂s(p_i; θ)/∂θ, the envelope's signed distance at the endpoint, central differences at the model's FD step
        const Eigen::Vector3f p = bm.endpoints[i].cast<float>();
        Eigen::Matrix<double, 6, 1> J;
        for (int k = 0; k < 6; ++k)
        {
            Eigen::Matrix<float, 6, 1> th = s0.vec(), tl = th;
            th(k) += float(eps_fd); tl(k) -= float(eps_fd);
            J(k) = (double(sdf_box(p, CountableBeliefState::from_vec(th))) - double(sdf_box(p, CountableBeliefState::from_vec(tl)))) / (2.0 * eps_fd);
        }
        const double var = std::max(0.0, double(J.dot(S.cast<double>() * J)));
        const double sigma = std::sqrt(s2 + var);
        w[i] = rc::ai::beam::ray_membership(env, bm, i, m, sigma, params_.beam, W);
    }
    return w;
}

void CountableBelief::accumulate_lidar_faces(const CountableBeliefState& s, const CountableFrame& f, Eigen::Matrix<float, 6, 6>& Id,
                                             Eigen::Matrix<float, 6, 1>& bd, double* E) const
{
    const auto& bm = f.beam;
    std::vector<Eigen::Vector3f> pts(bm.endpoints.size());
    for (std::size_t i = 0; i < pts.size(); ++i) pts[i] = bm.endpoints[i].cast<float>();
    const std::vector<double> q = lidar_q(f);
    const std::vector<double> wgt = lidar_member_weights(f);   // A3: P(the endpoint is a return from this object), fixed over the update
    double sum_w = 0.0;
    for (const double x : wgt) sum_w += x;
    const Eigen::Vector3d o = bm.origin;
    if (not (sum_w > 0.0)) return;   // Σw = 0 ⇒ no term
    rc::face::Input in;
    in.points = &pts;
    in.weights = &wgt;
    in.sigma2 = sigma2();
    in.cam = o.cast<float>();
    in.q = 0.25f * params_.clutter_frac;   // as the camera: the clutter prior's share beyond ONE of the four sides
    in.sigma_s2 = double(params_.model_sigma_m) * double(params_.model_sigma_m);
    const auto& S = covariance();
    in.sigma_yaw = std::sqrt(std::max(1e-8f, S(5, 5)));
    in.sigma_H = std::sqrt(std::max(1e-8f, S(2, 2)));
    const bool labeller = f.complement.has_value() and f.complement->ok();
    if (labeller)
        in.touch = rc::face::border_touch(f.complement->source.mask_pixels, f.complement->source.cols, f.complement->source.rows,
                                          f.complement->stride_px);
    rc::vis::Camera vc;
    if (labeller) vc = labeller_camera(f, in);   // else the default Camera: nothing is labelled
    const rc::vis::Uncertainty vu{double(in.sigma_yaw), double(in.sigma_H)};
    const rc::vis::Ranger ranger{o, f.lidar_sensor.ring_elev_rad, f.lidar_sensor.az_step_rad};
    const double floor_m = f.lidar_sensor.range_sigma_floor_m, k_rel = f.lidar_sensor.range_k_rel;
    const auto span = params_.span();
    std::array<double, 4> top_share{}, across{};   // at the iterate: set by `measured`, read by `noise` (accumulate calls measured first)
    in.measured = [&](float cx, float cy, float H, float w, float h, float yaw) -> std::array<double, 4>
    {
        const double z0 = span.z0(double(H));
        // without a labeller the default Camera labels nothing (no projection), so the renderer still gives the geometry (the spacing)
        // and every face is censored: m_k = 0
        const auto vp = rc::vis::visible_part({cx, cy, z0, double(H) - z0, w, h, yaw}, ranger, vc, vu);
        top_share = vp.top_share;
        across = vp.across_spacing_m;
        if (not labeller) return {0.0, 0.0, 0.0, 0.0};
        return vp.measured;
    };
    // σ_lat,k = (the spacing across the edge that ends at plane k, projected on the surface that ends there: A1, computed by the
    // renderer at the iterate) / √12. The renderer's value is per plane at the iterate and ranges the band's centre, so `at` is not
    // used (the same ρ scaling, without a second evaluation point). σ_rng = hypot(floor, k_rel·ρ) at `at`. Positive whenever the
    // renderer has a band for the plane (across > 0: ρ > 0, spacing > 0); a plane with no band at all gives 0.
    in.noise = [&](int k, const Eigen::Vector3d& at) -> rc::face::FaceNoise
    {
        const double rho = (at - o).norm();
        return {across[std::size_t(k)] / std::sqrt(12.0), std::hypot(floor_m, k_rel * rho)};
    };
    rc::face::Diag dg;
    Eigen::Matrix<float, 6, 6> I0 = Eigen::Matrix<float, 6, 6>::Zero();
    Eigen::Matrix<float, 6, 1> b0 = Eigen::Matrix<float, 6, 1>::Zero();
    rc::face::accumulate(in, s.cx, s.cy, s.H, s.w, s.h, s.yaw, I0, b0, E, &dg);
    Id += I0; bd += b0;
    last_lidar_face_diag_ = {dg.e, dg.r, dg.m, dg.sigma, {0.5 * s.w, 0.5 * s.w, 0.5 * s.h, 0.5 * s.h}, dg.v_top, o.cast<float>(), pts.size(),
                             top_share, across, bm.q_sum, last_lidar_face_diag_.seq + 1, sum_w};
}

void CountableEngineModel::accumulate_camera_extra(const State& s, const Frame& f, Mat6& Id, Vec6& bd, double* E) const
{
    b->accumulate_top(s, f, Id, bd, E);
    if (camera_points_off(f)) { b->accumulate_faces(s, f, Id, bd, E); return; }   // step 3b: no footprint boost, no complement
    if (not b->size_prior_off_ and not b->params_.size_from_prior)   // size considered: no data on it, no boost to hold it
        b->accumulate_footprint(s, f, Id, bd, /*anchor*/ false, E);
    b->accumulate_mask_complement(s, f, Id, bd, E);   // dining free space: only when the fitter staged the complement
}

// ─── Dining free space: the camera mask's complement (countable_mask_complement.h) ───────────────────────────────────────────────
// The model's solid parts in the beam order (beam_parts: the rows that are not regions, or the envelope; then the panel), each with
// its transmission (the [[shape.part]] row's) and, for an outline-variant row, P(disc) at this state's size (NI1 F1, round_share).
std::vector<rc::complement::Part> CountableBelief::complement_parts(const CountableBeliefState& s) const
{
    const auto T = parts_table();
    const auto bp = beam_parts(s);
    std::vector<rc::complement::Part> out;
    out.reserve(bp.size());
    std::vector<const rc::manifest::ShapePart*> rows;
    if (T.model_uses_parts())
        for (const auto& S : T.parts) if (not S.region) rows.push_back(&S);
    const double p_disc = rc::manifest::round_share(params_.size_mixture, {double(s.H), double(s.w), double(s.h)});
    for (std::size_t i = 0; i < bp.size(); ++i)
    {
        rc::complement::Part P;
        P.c = bp[i].c; P.yaw = bp[i].yaw; P.half = bp[i].half;
        if (i < rows.size())
        {
            P.transmission = double(rows[i]->transmission);
            P.p_disc = rows[i]->outline_variant ? p_disc : 0.0;
        }
        out.push_back(P);
    }
    return out;
}

void CountableBelief::accumulate_mask_complement(const CountableBeliefState& s, const CountableFrame& f,
                                                 Eigen::Matrix<float, 6, 6>& Id, Eigen::Matrix<float, 6, 1>& bd, double* E) const
{
    if (not f.complement or not f.complement->ok()) return;
    const auto& mc = *f.complement;
    const auto var = [this](double rho)
    {
        const double lat = double(params_.range_noise_lat_per_m) * rho;
        return double(params_.sigma_base_m) * double(params_.sigma_base_m) + lat * lat;   // the model's own point variance at ρ
    };
    std::vector<double> r0, rp, rm;
    const double E0 = rc::complement::residuals(complement_parts(s), mc, var, r0);
    if (E) *E += E0;
    if (not (E0 > 0.0)) return;
    const Eigen::Matrix<float, 6, 1> base = s.vec();
    const double h = double(params_.fd_eps);
    Eigen::Matrix<double, Eigen::Dynamic, 6> J(Eigen::Index(r0.size()), 6);
    for (int j = 0; j < 6; ++j)
    {
        Eigen::Matrix<float, 6, 1> vp = base, vm = base;
        vp(j) += float(h); vm(j) -= float(h);
        (void)rc::complement::residuals(complement_parts(CountableBeliefState::from_vec(vp)), mc, var, rp);
        (void)rc::complement::residuals(complement_parts(CountableBeliefState::from_vec(vm)), mc, var, rm);
        for (std::size_t i = 0; i < r0.size(); ++i) J(Eigen::Index(i), j) = (rp[i] - rm[i]) / (2.0 * h);
    }
    const Eigen::Map<const Eigen::VectorXd> r(r0.data(), Eigen::Index(r0.size()));
    Id += (J.transpose() * J).cast<float>();
    bd -= (J.transpose() * r).cast<float>();
}

// θ-ONLY, unsaturated: the room axis (once per anchor, T6-1, on an admissible camera frame) and the short-height prior. The
// wall terms (flush / stand-off, no-cross; WD3: no parallel) are NOT here any more: they are the wall latent's priors, entered once
// (accumulate_wall_prior, F1.4) — the no-cross hinge re-entered here on every update pinned a parked toilet to the millimetre.
// The SHORT-HEIGHT prior is a CLASS prior on H, so it enters with the class prior, ONCE (owner ruling 12-10, HP1: "enter once,
// all classes"): on the update that enters the class Gaussian (the engine's first update, x̄ = class_prior_mean), and never again;
// a recalled posterior (first_update_done set) already holds it. Its information is absorbed into P like the size mixture's
// below. Re-entered on every update — as it was — the θ-only information is cumulative, so the hinge was counted N times: σ_H
// collapsed as 1/√(gain·n) once the own height reached plaus_height_min (OF1 1b NEES 4.19), and a cup under a table, whose first
// update runs at the table's base, kept H pinned at the table (+25σ). Same treatment as the no-cross hinge's deletion (F1.4, ruling
// 11-24) and the size mixture's once-entry (TB1): the one-sided form stays, counted once.
void CountableEngineModel::accumulate_extra(const State& s, const Frame& f, Mat6& Id, Vec6& bd, double* E) const
{
    if (not b->first_update_done())
        b->accumulate_short_height(s, Id, bd, /*fixed_precision*/ true, E);
    // TB1: the class size MIXTURE (common/concept_manifest/size_mixture.h), on the update that enters the class prior only — the
    // engine's first update (persistent_engine.h: x̄ = class_prior_mean, P̄ = prior_cov_diag, counted once). That Gaussian's
    // (H, w, h) block is the mixture's moments (the config loader requires it), and this term is −log mix + log N(μ̄, Σ̄): the first
    // update's prior on the size IS the mixture. Its information enters P (θ-only, absorbed); after that update it is never
    // re-entered, and a recalled posterior (first_update_done set) never sees it. A class prior, so off in the likelihood-only
    // size summary (size_prior_off_).
    const auto& P = b->params_;
    if (P.size_mixture.empty() or b->size_prior_off_ or b->first_update_done()) return;
    const std::array<double, 3> z{double(s.H), double(s.w), double(s.h)};
    const std::array<double, 3> mu{double(P.prior_height_m), double(P.prior_footprint_m), double(P.depth_mean())};
    const std::array<double, 3> sd{double(P.prior_height_std), double(P.prior_footprint_std), double(P.depth_std())};
    const auto c = rc::manifest::size_mixture_correction(P.size_mixture, z, mu, sd);
    constexpr std::array<int, 3> idx{2, 3, 4};   // (H, w, h) in θ = (cx, cy, H, w, h, yaw)
    for (std::size_t i = 0; i < 3; ++i)
    {
        Id(idx[i], idx[i]) += float(c.info[i]);
        bd(idx[i]) -= float(c.grad[i]);
    }
    if (E) *E += c.energy;
}

// TB1 round 1 (review I2). The GN step carries the mixture as Σ_k r_k Λ_k (the curvature of the mode reached): the right local
// model for the steps, but as the POSTERIOR covariance it is the chosen type's — a front-only 1.8 × 0.8 at H 0.73 then reported a
// desk's short side at the desk's σ, and the prior never re-enters to revise it. Here, once, at the first update's mode z = (H, w, h):
//   D   = Σ_z⁻¹ − Σ_k r_k Λ_k        the data's information on z (the z-marginal precision less the prior's GN share; P̄'s class
//                                    prior is diagonal and enters J_zz only, so this is the data's Schur complement); PSD-projected;
//   η   = D z + Σ_k r_k Λ_k (z − μ_k) the data's information vector (at the mode the data's gradient balances the prior's);
//   per component: A_k = D + Λ_k, m_k = A_k⁻¹(η + Λ_k μ_k), and its evidence
//   log w_k = log π_k + ½ log|Λ_k| − ½ log|A_k| − ½ (μ_kᵀΛ_kμ_k − (η + Λ_kμ_k)ᵀ A_k⁻¹ (η + Λ_kμ_k))   (Gaussian data × component k);
//   Σ_mm = Σ_k w_k (A_k⁻¹ + (m_k − z)(m_k − z)ᵀ)   the mixture posterior's second moment ABOUT THE MODE z (the reported mean),
// full 3 × 3: the types' spread and the w ↔ h swap's anti-coupling included. dI = Σ_mm⁻¹ − Σ_z⁻¹ on (H, w, h): adding it to the
// information makes the z-marginal of P exactly Σ_mm. A singular D (an extent no sensor saw) is fine: the information form needs no
// D⁻¹. The covariance only; the mode, the steps and the energy keep the exact mixture.
bool CountableEngineModel::first_update_cov_info(const State& s, const Eigen::Matrix<double, 6, 6>& Sigma_theta,
                                                 Eigen::Matrix<double, 6, 6>& dI) const
{
    const auto& P = b->params_;
    if (P.size_mixture.empty() or b->size_prior_off_ or b->first_update_done()) return false;
    using M3 = Eigen::Matrix3d;
    using V3 = Eigen::Vector3d;
    constexpr std::array<int, 3> idx{2, 3, 4};
    const V3 z(double(s.H), double(s.w), double(s.h));
    M3 Sz;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) Sz(i, j) = Sigma_theta(idx[std::size_t(i)], idx[std::size_t(j)]);
    const Eigen::LDLT<M3> Sz_ldlt(Sz);
    if (Sz_ldlt.info() != Eigen::Success or not (Sz_ldlt.vectorD().minCoeff() > 0.0)) return false;
    const M3 Sz_inv = Sz_ldlt.solve(M3::Identity());
    const std::array<double, 3> mu0{double(P.prior_height_m), double(P.prior_footprint_m), double(P.depth_mean())};
    const std::array<double, 3> sd0{double(P.prior_height_std), double(P.prior_footprint_std), double(P.depth_std())};
    const auto c = rc::manifest::size_mixture_correction(P.size_mixture, {z(0), z(1), z(2)}, mu0, sd0);
    M3 Lgn = M3::Zero();
    V3 g = V3::Zero();
    for (std::size_t k = 0; k < P.size_mixture.size(); ++k)
        for (int i = 0; i < 3; ++i)
        {
            const double lam = 1.0 / (P.size_mixture[k].std[std::size_t(i)] * P.size_mixture[k].std[std::size_t(i)]);
            Lgn(i, i) += c.r[k] * lam;
            g(i) += c.r[k] * lam * (z(i) - P.size_mixture[k].mean[std::size_t(i)]);
        }
    M3 D = Sz_inv - Lgn;
    D = 0.5 * (D + D.transpose());
    {   // numerical hygiene, not a model term: the data's information is PSD; round-off below 0 is projected to 0
        const Eigen::SelfAdjointEigenSolver<M3> es(D);
        D = es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).asDiagonal() * es.eigenvectors().transpose();
    }
    const V3 eta = D * z + g;
    const std::size_t K = P.size_mixture.size();
    std::vector<double> lw(K);
    std::vector<V3> mk(K);
    std::vector<M3> Ak_inv(K);
    double mx = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k)
    {
        const auto& ck = P.size_mixture[k];
        const V3 m(ck.mean[0], ck.mean[1], ck.mean[2]);
        const V3 lamv(1.0 / (ck.std[0] * ck.std[0]), 1.0 / (ck.std[1] * ck.std[1]), 1.0 / (ck.std[2] * ck.std[2]));
        const M3 A = D + M3(lamv.asDiagonal());
        const Eigen::LLT<M3> llt(A);
        if (llt.info() != Eigen::Success) return false;
        Ak_inv[k] = llt.solve(M3::Identity());
        const V3 bk = eta + lamv.cwiseProduct(m);
        mk[k] = Ak_inv[k] * bk;
        const double logdetA = 2.0 * M3(llt.matrixL()).diagonal().array().log().sum();
        lw[k] = std::log(ck.weight) + 0.5 * lamv.array().log().sum() - 0.5 * logdetA - 0.5 * (m.dot(lamv.cwiseProduct(m)) - bk.dot(mk[k]));
        mx = std::max(mx, lw[k]);
    }
    double wsum = 0.0;
    for (auto& w : lw) { w = std::exp(w - mx); wsum += w; }
    M3 Smm = M3::Zero();
    for (std::size_t k = 0; k < K; ++k)
    {
        const V3 d = mk[k] - z;
        Smm += (lw[k] / wsum) * (Ak_inv[k] + d * d.transpose());
    }
    const Eigen::LLT<M3> smm(Smm);
    if (smm.info() != Eigen::Success) return false;
    const M3 dz = smm.solve(M3::Identity()) - Sz_inv;
    dI.setZero();
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) dI(idx[std::size_t(i)], idx[std::size_t(j)]) = dz(i, j);
    return true;
}

// WD3 fix round 1 (review I2): the room axis (once per anchor, T6-1, on an admissible camera frame), as the engine's axis channel —
// evaluated at θ + B_axis b, i.e. on yaw relative to the staged wall's TRUE direction (persistent_engine.h kAxis). The axis comes from
// the staged outline, which carries the staged wall's direction error φ; marginalising φ makes the prior's yaw variance σ_axis² + var φ,
// so the reported yaw carries the wall-direction error that the retired parallel term used to carry (no new constant). ⚠ The axis is
// the whole outline's, read here as the staged wall's direction: exact for a room whose walls share one direction error, an
// over-statement of the axis error when the edges' errors are independent (the axis then averages them). It also over-states the
// COUPLING (WD3 re-review 1): tied to ONE wall's φ, anything that moves φ̂ (the stand-off through its lever, the containment) turns
// the inferred axis, and so the yaw, by that wall's whole move; an averaged axis would move by that wall's share only. Bounded by σ_φ
// (≈ 0.4° at the corner stand-in), a note, not a defect — the plausible route of the in-sample nightstand rms 3.59° → 4.15°.
void CountableEngineModel::accumulate_axis_prior(const State& s, const Frame& f, Mat6& Id, Vec6& bd, double* E) const
{
    const bool admissible = not f.points.empty() and not f.lidar_only;
    if (admissible and not b->size_prior_off_ and f.room_axis_ok and not b->axis_prior_added_)
        b->accumulate_room_axis(s, f, Id, bd, E);
}

namespace
{
rc::ai::engine::WallAnchor anchor_of(const WallRef& w)
{
    rc::ai::engine::WallAnchor a;
    a.ok = w.ok;
    a.keyed = w.edge >= 0;
    a.room = w.room;
    a.edge = w.edge;
    // WD1: the latent is referred to the point where the line's offset and direction are uncorrelated (wall_prior_of): δ's
    // marginal there and φ's (the direction latent; 0 ⇒ none, BASE's offset-only δ).
    const WallPriorOf pr = wall_prior_of(w);
    a.p = pr.ref.cast<double>();
    a.n = w.n.cast<double>();
    a.sigma_m = double(pr.sigma_off);
    a.length_m = double(w.length_m);
    a.sigma_dir = double(pr.sigma_dir);
    return a;
}
}   // namespace

rc::ai::engine::WallAnchor CountableEngineModel::wall_anchor(const Frame& f) const { return anchor_of(f.wall); }

float CountableBelief::seed_height(const std::vector<Eigen::Vector3f>& pts, float sigma_top) const
{
    const float H0 = params_.height_prior_mean(), sH = params_.height_prior_std();   // OF1 Task 7: the instance's H prior
    if (pts.empty() or not (sH > 0.0f) or not (sigma_top > 0.0f)) return H0;
    const double R = double(params_.sigma_base_m) * double(params_.sigma_base_m);
    std::vector<std::pair<float, double>> zw(pts.size());   // (z, box share)
    CountableBeliefState s = state_;
    s.H = H0;
    constexpr int kEmIters = 10;                            // EM iterations (a solver constant)
    for (int it = 0; it < kEmIters; ++it)
    {
        double wsum = 0.0;
        for (std::size_t i = 0; i < pts.size(); ++i)
        {
            const double db = sdf_box(pts[i], s), dh = sdf_headboard(pts[i], s);
            // share = e^{−db²/2R} / (e^{−db²/2R} + e^{−dh²/2R}) in the log domain; no headboard (dh = +inf) ⇒ 1
            const double share = std::isinf(dh) ? 1.0 : 1.0 / (1.0 + std::exp((db * db - dh * dh) / (2.0 * R)));
            zw[i] = {pts[i].z(), share};
            wsum += share;
        }
        if (not (wsum > 0.0)) return H0;
        std::ranges::sort(zw, {}, &std::pair<float, double>::first);
        double acc = 0.0;
        float top = zw.back().first;
        for (const auto& [z, w] : zw) { acc += w; if (acc >= 0.95 * wsum) { top = z; break; } }
        const float a = 1.0f / (sH * sH), b = 1.0f / (sigma_top * sigma_top);
        s.H = (a * H0 + b * top) / (a + b);                // the MAP of the class prior and the box's own top
    }
    return s.H;
}

CountableBelief::WallMean CountableBelief::wall_mean(const WallRef& w) const
{
    WallMean m;
    const auto a = anchor_of(w);
    m.ref = a.p.cast<float>();
    m.t = Eigen::Vector2f(w.n.y(), -w.n.x());
    with_engine([&](const auto& e) { m.delta = float(e.wall_offset_mean(a)); m.phi = float(e.wall_direction_mean(a)); });
    return m;
}
float CountableBelief::wall_offset_mean(const WallRef& w) const { return wall_mean(w).delta_at(w.p); }
WallRef CountableBelief::true_wall(const WallRef& w) const
{
    WallRef o = w;
    if (not w.ok) return o;
    const WallMean m = wall_mean(w);
    o.p = w.p + m.delta_at(w.p) * w.n;
    if (m.phi != 0.0f)
    {   // ẑ-rotation of n by φ̄ (counter-clockwise, the latent's sense: the offset grows along t)
        const float c = std::cos(m.phi), sn = std::sin(m.phi);
        o.n = Eigen::Vector2f(c * w.n.x() - sn * w.n.y(), sn * w.n.x() + c * w.n.y());
    }
    return o;
}

// The wall latent's priors (F1.4), entered ONCE at the instance's first association with a wall edge, at s = θ + B_w b (the
// object relative to the TRUE wall, staged line + δ·n). After that entry only data move θ and δ.
//  · flush / stand-off: the back-face gap minus δ is N(standoff_m, standoff_std_m²) — the class manifest's typical real
//    placement — weighted by the flush posterior (adjacency earns it, as before). σ_wall is NOT in its variance any more:
//    it is δ's marginal. standoff_std_m ≤ 0 keeps the old flush form (mean 0, precision wall_precision).
//  · (WD3, 2026-12-04: the parallel term — the back face parallel to the wall at λ = 1/(σ_wall/L)² — is retired; see wall_terms.)
//  · NO separate no-cross term (coordinator ruling 11-24, option 1). The stand-off prior N(gap − δ; μ ≥ 0, σ) already carries
//    the class knowledge "the back stands at or off the wall"; a one-sided probit on top (−log Φ(gap/σ_wall), tried in the first
//    F1.4 commit) counted σ_wall twice (δ's marginal AND its scale) and pushed a FLUSH box ~2 cm into the room on its one entry
//    (φ/Φ(0) = 0.80): creep_set_test's wall-on cases and four persistent_belief_test checks failed on it. The probit was to stay
//    only for a class declaring no stand-off; every class on this binary (bed, nightstand, toilet) declares one, so it is
//    deleted. A class without a stand-off gets the old flush form once (mean 0, precision wall_precision) and no no-cross.
//    The legacy path keeps its own no-cross hinge (wall_no_cross_precision).
void CountableEngineModel::set_report_curvature(bool on) const { b->report_curvature_ = on; if (not on) b->has_wall_chan_cov_ = false; }
void CountableEngineModel::set_wall_channel_cov(const Eigen::Matrix<double, 6, 6>& S) const { b->wall_chan_cov_ = S; b->has_wall_chan_cov_ = true; }
void CountableEngineModel::relabel_for_capped_move(int k) const { b->relabel_labels(k); }

void CountableEngineModel::accumulate_wall_prior(const State& s, const Frame& f, Mat6& Id, Vec6& bd, double* E) const
{
    const CountableBeliefParams& P = b->params_;
    if (not f.wall.ok) return;
    if (not b->size_prior_off_ and P.wall_precision > 0.0f)
    {   // WF1: the attachment mixture (CountableBelief::attachment): −log of {attached, free}, its Gauss–Newton form
        const CountableBelief::Attachment at = b->attachment(s, f);   // the factor's message: energy, gradient, GN Hessian
        // round 2 (I-D): the GN steps with the EM majoriser (at.hess); the posterior reports the moment-matched gap information
        Id.noalias() += b->report_curvature_ ? at.hess_report : at.hess;
        bd.noalias() += -at.grad;
        if (E) *E += at.energy;
    }
}

// CW1: the prior's SUPPORT on the persistent path — no footprint corner past a room wall (countable_containment.h has the model,
// the derivation of the profiled one-sided form and the corner handling). Every object, attached or not, and every measured update:
// the engine puts it in the energy its GN minimises (the mode respects it) and in the move statistic's factor, and leaves it out of
// the posterior covariance (a support restriction is idempotent; its information must not accumulate — persistent_engine.h,
// update() step 4). A prior on θ ONLY: each wall's error is profiled out with its own marginal (the staged wall's: the latent's
// carried δ̄, v = wo; the others: the staged σ², the flagged stand-in), so the wall latent is never moved by it. Exactly 0 while every
// corner is inside, so a mid-room object and a back-on object at its stand-off are untouched.
//   The region: the frame's room polygon with the staged edge moved by δ̄ (all walls, any corner of the room), else the staged
//   wall's half-plane moved by δ̄ (a dump recorded before CW1 carries no polygon), else nothing.
void CountableEngineModel::accumulate_containment(const State& s, const Frame& f, const rc::ai::engine::WallOffset& wo, Mat6& Id,
                                                  Vec6& bd, double* E) const
{
    const CountableBeliefParams& P = b->params_;
    if (b->containment_off_for_test_ or not (P.model_sigma_m > 0.0f)) return;
    const bool poly = f.room_polygon.size() >= 3;
    if (not poly and not f.wall.ok) return;
    namespace ct = rc::containment;
    const float s2 = P.model_sigma_m * P.model_sigma_m;
    const float vs = f.wall.ok ? f.wall.sigma_m * f.wall.sigma_m : 0.0f;       // ⚠ the stand-in σ² of every non-staged edge
    const bool latent = wo.var >= 0.0 and f.wall.ok;                            // the staged wall carries the wall latent
    // WD1: the staged edge's error is the 2-D latent (δ, φ) referred to wo.ref: at along-coordinate s = (q − ref)·t its offset is
    // N(δ̄ + s·φ̄, v_δ + 2s·c + s²·v_φ). φ̄ = v_φ = c = 0 (no direction latent) is the 1-D CW1 form exactly.
    const Eigen::Vector2f tw(f.wall.n.y(), -f.wall.n.x());
    const Eigen::Vector2f ref = latent ? Eigen::Vector2f(wo.ref.cast<float>()) : f.wall.p;
    const float dmean = latent ? float(wo.mean) : 0.0f, pmean = latent ? float(wo.phi_mean) : 0.0f;
    const float vdd = latent ? float(wo.var) : vs, vpp = latent ? float(wo.phi_var) : 0.0f, vdp = latent ? float(wo.cov) : 0.0f;
    const auto s_of = [&](const Eigen::Vector2f& q) { return (q - ref).dot(tw); };
    const auto mean_at = [&](const Eigen::Vector2f& q) { return dmean + s_of(q) * pmean; };
    const auto var_at = [&](float sa) { return vdd + 2.0f * sa * vdp + sa * sa * vpp; };
    const int staged = (poly and f.wall.ok and f.wall.edge >= 0 and f.wall.edge < int(f.room_polygon.size())) ? f.wall.edge : -1;
    std::vector<Eigen::Vector2f> region;
    if (poly)
    {   // the staged edge moved to the latent's mean line: each of its two vertices by the mean offset there (a turn moves them apart)
        region = f.room_polygon;
        if (staged >= 0)
        {
            const std::size_t i0 = std::size_t(staged), i1 = (i0 + 1) % region.size();
            const float m0 = mean_at(region[i0]), m1 = mean_at(region[i1]);
            region[i0] += m0 * f.wall.n;
            region[i1] += m1 * f.wall.n;
        }
    }
    // the half-plane fallback: the staged line moved to the mean line (through the foot moved by its mean offset, n turned by φ̄)
    const Eigen::Vector2f wp = f.wall.p + mean_at(f.wall.p) * f.wall.n;
    const Eigen::Vector2f wn = pmean != 0.0f ? Eigen::Vector2f(std::cos(pmean) * f.wall.n.x() - std::sin(pmean) * f.wall.n.y(),
                                                               std::sin(pmean) * f.wall.n.x() + std::cos(pmean) * f.wall.n.y())
                                             : f.wall.n;
    for (const auto& k : ct::corners(s.cx, s.cy, s.w, s.h, s.yaw))
    {
        const ct::Signed sd = ct::signed_distance(k.p, region, f.wall.ok, wp, wn);
        if (not (sd.d < 0.0f)) continue;                                  // inside (or on the boundary): exactly 0
        const Eigen::Vector2f foot = k.p - sd.d * sd.grad;                // the nearest boundary point (d < 0, grad toward it)
        bool on_staged = not poly;                                        // the half-plane is the staged wall
        float v = 0.0f;
        Eigen::Vector2f dv_term = Eigen::Vector2f::Zero();                // Σ_j (u·n_j) v_j (I − uuᵀ) n_j at a vertex (M-a)
        if (poly)
        {
            const int m = int(region.size());
            if (sd.t > 0.0f and sd.t < 1.0f)
            {   // an edge's interior: u = its normal
                on_staged = sd.edge == staged;
                v = on_staged ? var_at(s_of(foot)) : vs;
            }
            else
            {   // a vertex: the two edges meeting there, weighted by (u·n_j)² (u = the corner's way back in); the staged edge's variance
                // at that vertex (WD1: its s is the vertex's, fixed in θ)
                const int e0 = sd.t <= 0.0f ? (sd.edge + m - 1) % m : sd.edge;
                const int e1 = (e0 + 1) % m;
                const float sv = s_of(region[std::size_t(e1)]);
                const auto edge_var = [&](int e) { return e == staged ? var_at(sv) : vs; };
                const Eigen::Vector2f n0 = ct::inward_normal(region, e0), n1 = ct::inward_normal(region, e1);
                const float c0 = sd.grad.dot(n0), c1 = sd.grad.dot(n1);
                v = c0 * c0 * edge_var(e0) + c1 * c1 * edge_var(e1);
                const Eigen::Matrix2f Pu = Eigen::Matrix2f::Identity() - sd.grad * sd.grad.transpose();
                dv_term = c0 * edge_var(e0) * (Pu * n0) + c1 * edge_var(e1) * (Pu * n1);
            }
        }
        else v = var_at(s_of(foot));
        const float lam = 1.0f / (s2 + v);
        const Eigen::Matrix<float, 2, 6> Jp = ct::corner_jacobian(k, s.w, s.h, s.yaw);
        const Vec6 J = (sd.grad.transpose() * Jp).transpose();
        Id.noalias() += lam * (J * J.transpose());
        // ∂E/∂q = λ d u + ½ d² ∂λ/∂q. At a vertex λ depends on q through u = (vertex − q)/|d|: ∂u/∂q = −(I − uuᵀ)/|d|, so
        // ½ d² ∂λ/∂q = −½ d² λ² ∂v/∂q = −d λ² Σ_j (u·n_j) v_j (I − uuᵀ) n_j  (|d| = −d outside). On the staged edge's interior (and
        // the half-plane) WD1's v depends on q through the foot's s (∂s/∂q = t to first order in φ̄): ½ d² ∂λ/∂q = −½ d² λ² (2c + 2s v_φ) t,
        // zero without a direction latent. Zero on another edge's interior (v fixed). The curvature keeps the Gauss–Newton λJJᵀ.
        Eigen::Vector2f gq = lam * sd.d * sd.grad - sd.d * lam * lam * dv_term;
        if (on_staged) gq -= 0.5f * sd.d * sd.d * lam * lam * (2.0f * vdp + 2.0f * s_of(foot) * vpp) * tw;
        bd.noalias() += -(Jp.transpose() * gq);
        if (E) *E += 0.5 * double(lam) * double(sd.d) * double(sd.d);
    }
}
static_assert(rc::ai::engine::PersistentEngine<CountableEngineModel>::kContainment
              and rc::ai::engine::PersistentEngine<CountableEngineModelBox>::kContainment,
              "CW1: the countable model's accumulate_containment no longer matches the engine's hook (it would silently switch off)");
static_assert(rc::ai::engine::PersistentEngine<CountableEngineModel>::kAxis and rc::ai::engine::PersistentEngine<CountableEngineModelBox>::kAxis,
              "WD3 I2: the countable model's accumulate_axis_prior no longer matches the engine's hook (the room axis would vanish)");

// Test hook (set_first_crossing_for_test): the 7c.6 first-crossing factor of f.lidar / f.lidar_extra in place of the beam set.
bool CountableEngineModel::accumulate_lidar_override(const State& s, const Frame& f, Mat6* Id, Vec6* bd, double* E) const
{
    if (not b->first_crossing_for_test_)
    {   // LiDAR face observations: the readiness probe (all null) and the information / energy calls, one decision (lidar_faces_apply)
        if (not b->lidar_faces_apply(f)) return false;
        if (Id or bd or E)
        {
            Mat6 I0 = Mat6::Zero();
            Vec6 b0 = Vec6::Zero();
            b->accumulate_lidar_faces(s, f, Id ? *Id : I0, bd ? *bd : b0, E);
        }
        return true;
    }
    if (Id and bd) b->accumulate_rays(s, f, *Id, *bd, /*first_crossing*/ true);
    if (E)
    {
        const bool convex = b->n_beam_parts() == 1;
        *E += rc::ai::lidar_rays_first_crossing_energy(*b, s, f.lidar, b->params_.model_sigma_m, convex);
        for (const auto& lr : f.lidar_extra)
            *E += rc::ai::lidar_rays_first_crossing_energy(*b, s, lr, b->params_.model_sigma_m, convex);
    }
    return true;
}

std::vector<rc::ai::beam::BeamPart> CountableEngineModel::beam_parts(const State& s) const { return b->beam_parts(s); }
const rc::ai::beam::BeamConfig& CountableEngineModel::beam_config() const { return b->params_.beam; }
void CountableEngineModel::apply_constraints(State& s) const { b->apply_constraints(s); }
bool CountableEngineModel::in_support(const State& s) const { return b->in_support(s); }
void CountableEngineModel::canonicalize(State& s) const { b->canonicalize(s); }
CountableEngineModel::Vec6 CountableEngineModel::shape_spread() const
{ return Eigen::Map<const Vec6>(b->params_.layer_spread_m.data()); }
std::array<bool, 6> CountableEngineModel::considered_dofs() const
{
    const bool on = b->params_.size_from_prior;
    std::array<bool, 6> held = b->model().answered_dofs();
    held[3] = held[3] or on; held[4] = held[4] or on;
    return held;
}
std::array<bool, 6> CountableEngineModel::answered_dofs() const
{
    std::array<bool, 6> a{};
    for (int i = 0; i < 6; ++i) a[std::size_t(i)] = b->confirmed(i);
    return a;
}
CountableEngineModel::Vec6 CountableEngineModel::prior_cov_diag() const { return b->prior_cov_diag(); }
// Q on the persistent path comes from the class PERMANENCE prior (owner ruling 11-25; MODEL_HISTORY.md §3, CONCEPT_AGENT_LIFECYCLE.md
// §4.1): no constant AI2ProcessStd* Q (round 5 removed it), and no absorbing Q = 0 either (round 5's start at 0 locked stiffness for
// ever). The hyperprior mean is q₀ = π·M per predict step, π = move_rate_per_day·dt/86400 (dt = predict_period_s) and M the move's
// variance: move_scale_m² on (cx, cy), move_scale_rad² on yaw, and on (H, w, h) the class size prior variance (a move may put a
// different instance of the class in the slot). Q is then inferred AROUND q₀ (engine spike-and-slab statistic + hyperprior
// pull-back). Q₀'s other uses, each now this class Q: the predict before the EM learns, inflate_for_age, the size summary's
// forgetting. The legacy path keeps AI2ProcessStd* bit for bit.
CountableEngineModel::Vec6 CountableEngineModel::jump_var() const
{
    const CountableBeliefParams& P = b->params_;
    const float m2 = P.move_scale_m * P.move_scale_m, r2 = P.move_scale_rad * P.move_scale_rad;
    const float H2 = P.prior_height_std * P.prior_height_std, f2 = P.prior_footprint_std * P.prior_footprint_std;
    const float d2 = P.depth_std() * P.depth_std();
    return (Vec6() << m2, m2, H2, f2, d2, r2).finished();
}
// ET1: the moves are a Poisson process of rate r = move_rate_per_day / 86400 per second (the manifest's [prior.permanence]; ⚠ the
// rates there are owner-stated guesses, not measured). Over one predict period T₀ = predict_period_s:
//   jump_prob = P(at least one move) = 1 − exp(−r·T₀), so the engine's 1 − (1 − π)^k over an interval of k periods is exactly
//               1 − exp(−r·k·T₀) — a rate, not a per-cycle probability;
//   Q₀ = E[#moves]·M = r·T₀·M — the compound-Poisson variance, i.e. the diffusion q̇ = r·M per second, which the engine scales by
//        the elapsed k = dt/T₀ (FrameLatents::q_scale).
// (BASE used r·T₀ for both: the same to first order in r·T₀ ≈ 1e-7.)
double CountableEngineModel::jump_prob() const
{
    const CountableBeliefParams& P = b->params_;
    return -std::expm1(-double(P.move_rate_per_day) * double(P.predict_period_s) / 86400.0);
}
CountableEngineModel::Vec6 CountableEngineModel::process_noise_diag() const
{
    const CountableBeliefParams& P = b->params_;
    return float(double(P.move_rate_per_day) * double(P.predict_period_s) / 86400.0) * jump_var();
}
rc::ai::engine::VolatilityConfig CountableEngineModel::volatility() const
{
    const CountableBeliefParams& P = b->params_;
    rc::ai::engine::VolatilityConfig v;
    v.infer = P.volatility_infer;
    v.sigma_omega = P.volatility_sigma;
    const Vec6 M = jump_var();
    v.jump_var.assign(M.data(), M.data() + 6);
    v.jump_prob = jump_prob();
    v.capped_discount = P.capped_move_discount;
    v.outlier_rate = P.frame_outlier_rate;
    v.outlier_spread_m = P.frame_outlier_spread_m;
    // GF2 (spec rev 1): the same object moved changes its pose, not its size — the size jumps only if a DIFFERENT instance is put in
    // the slot (replace_share of the moves; the manifest's [prior.permanence]). 1 ⇒ the single slab (jump_var_same left empty).
    if (P.replace_share < 1.0f)
    {
        Vec6 Ms = M;
        Ms(2) = 0.0f; Ms(3) = 0.0f; Ms(4) = 0.0f;   // H, w, h
        v.jump_var_same.assign(Ms.data(), Ms.data() + 6);
        v.replace_share = std::max(0.0, double(P.replace_share));
    }
    return v;
}

// The size has a class mean, the position has none (centred on the seed), the yaw's class mean is the room axis' multiple of
// 90° nearest the seed (4-fold: it never decides front/back).
Eigen::Matrix<double, 6, 1> CountableEngineModel::class_prior_mean(const State& seed, const Frame& f) const
{
    const CountableBeliefParams& P = b->params_;
    Eigen::Matrix<double, 6, 1> x = seed.vec().cast<double>();
    x(2) = double(P.height_prior_mean());   // OF1 Task 7: resting, the own height above the staged base
    x(3) = double(P.prior_footprint_m);
    x(4) = double(P.depth_mean());
    if (f.room_axis_ok)
    {
        const double seed_yaw = double(seed.yaw);
        x(5) = seed_yaw - std::remainder(seed_yaw - double(f.room_axis), 0.5 * M_PI);
    }
    return x;
}
const CountableEngineModel::State& CountableEngineModel::state() const { return b->state_; }
void CountableEngineModel::set_state(const State& s) { b->state_ = s; }
CountableEngineModel::Mat6 CountableEngineModel::covariance() const { return b->Sigma_; }
void CountableEngineModel::set_covariance(const Mat6& S) { b->Sigma_ = S; }
rc::ai::engine::SolverConfig CountableEngineModel::solver() const
{
    const CountableBeliefParams& P = b->params_;
    rc::ai::engine::SolverConfig c;
    c.iters_max = P.gn_iters_max;
    c.tol_m = P.gn_tol_m;
    c.tol_rad = P.gn_tol_rad;
    c.tol_sigma = P.gn_tol_sigma;
    c.reject_all_for_test = P.gn_reject_all_for_test;
    c.gn_trace = P.gn_trace;
    c.diag_cam = P.diag_cam;
    c.restart = b->first_crossing_for_test_;   // the 7c.7 update the "Reduction" item compares against
    return c;
}

// ── The cycle around the engine ──

// sanitize_covariance under persistent: the engine re-seeds the joint (θθ the class P, latents at their last marginals, e at
// the last Σ_pose, b = 0, ℓ kept, the class prior re-enters); both anchor flags clear so the relational prior re-enters once.
void CountableBelief::sanitize_joint()
{
    if (not with_engine_mut([&](auto& e) { auto m = model_of(e); return e.sanitize(m); })) return;
    axis_prior_added_ = false;
    omega_ = omega0_; vol_n_ = 0.0f; vol_s_.setZero();
    size_lik_ = {};
    nd_info_.setZero(); nd_eta_.setZero();
    std::printf("CountableBelief: DEGENERATE joint P (non-finite or non-positive diagonal) — re-seeded from prior\n");
    if (std::ranges::any_of(confirmed_, [](const auto& c) { return c.has_value(); })) hold_confirmed();
}

bool CountableBelief::confirm(int dof, double mean, double var)
{
    if (dof < 0 or dof >= N or not std::isfinite(mean) or not std::isfinite(var) or not (var > 0.0)) return false;
    if (not can_confirm()) return false;
    confirmed_[std::size_t(dof)] = Stated{mean, var};
    hold_confirmed();
    return true;
}
void CountableBelief::hold_confirmed()
{
    bool same = true;
    for (int i = 0; i < N; ++i)
        if (const auto& c = confirmed_[std::size_t(i)]; c)
        {   // the engine holds P in double: compared at the float resolution of what is published
            const double e = double(state_.vec()(i)) - c->mean;
            same = same and std::abs(i == 5 ? std::remainder(e, 2.0 * M_PI) : e) < 1e-6 * std::max(1.0, std::abs(c->mean))
                   and std::abs(double(Sigma_(i, i)) / c->var - 1.0) < 1e-6;
        }
    if (same) return;
    with_engine_mut([&](auto& g)
    {
        std::vector<typename std::remove_reference_t<decltype(g)>::Said> said;
        for (int i = 0; i < N; ++i) if (const auto& c = confirmed_[std::size_t(i)]; c) said.push_back({i, c->mean, c->var});
        auto m = model_of(g);
        g.set_marginals(m, said);
    });
    prior_mean_ = state_.vec();
}
void CountableBelief::turn_confirmed(int k)
{
    quarter_turns_ += k;
    if (k % 2) std::swap(confirmed_[3], confirmed_[4]);
    if (confirmed_[5]) confirmed_[5]->mean = std::remainder(confirmed_[5]->mean + k * 0.5 * M_PI, 2.0 * M_PI);
}
void CountableBelief::predict_theta_joint(float q_scale)
{
    with_engine_mut([&](auto& e) { auto m = model_of(e); e.predict(m, q_scale); });
    prior_mean_ = state_.vec();
}

rc::ai::engine::FrameLatents<CountableBelief::N> CountableBelief::frame_latents(const CountableFrame& f) const
{
    rc::ai::engine::FrameLatents<N> fl;
    fl.rho_cam = f.rho_cam;   fl.rho_L = f.rho_L;
    fl.sig2_cam = f.sig2_cam; fl.sig2_L = f.sig2_L;
    fl.fresh_c = f.fresh_cam; fl.fresh_L = f.fresh_L; fl.fresh_c_01 = f.fresh_cam_xy; fl.run_cam = f.run_cam;
    fl.rho_chain  = f.rho_chain;
    fl.sigma_pose = f.sigma_pose;
    fl.chain_dr   = f.chain_dr;
    fl.robot_xy   = f.robot_xy;
    fl.camera_xy  = f.camera_xy;
    fl.view       = f.view;
    fl.camera_measured = not f.points.empty();
    fl.lidar_measured  = lidar_measured(f);
    fl.foreign_boxes   = f.foreign_boxes;
    fl.mask_error_rate = f.mask_error_rate;
    fl.camera_origin   = f.view_cam;           // dining free space: per-pixel neighbour ownership on the points' rays
    fl.q_scale         = q_scale_of(f.dt_s);   // ET1: the θ predict spans the elapsed capture time
    fl.camera_weight   = f.look_weight;        // FX1: the camera channel tempered by this capture's nominal looks
    fl.lidar_weight    = f.lidar_look_weight;  // FX2: the beam channel by this sweep's (the LiDAR's own ACF)
    fl.noise_scale     = f.noise_scale;        // GF2: the learned noise scale λ̂ (R·λ̂ on both channels)
    return fl;
}

bool CountableBelief::lidar_measured(const CountableFrame& f) const
{
    if (not params_.persistent or first_crossing_for_test_)
    {   // today's rule (the flag-off path and the fitter's rays_usable, unchanged)
        const auto usable = [](const rc::ai::LidarRays& r) { return not r.endpoints.empty() and r.precision > 0.0f; };
        return usable(f.lidar) or std::ranges::any_of(f.lidar_extra, usable);
    }
    // spec 7c.8 rev 3.3.11: measured ⇔ the staged set is non-empty and the camera attributes something to it (Σ q_i > 0, q
    // unfloored; Σ m_i cannot tell, m_i ≥ ε_px always). κ is no longer read here (nor anywhere in the energy).
    namespace bm = rc::ai::beam;
    switch (bm::beam_readiness(f.beam, params_.beam))
    {
        case bm::Readiness::kMeasured: return true;
        case bm::Readiness::kEmpty:    return false;
        case bm::Readiness::kInconsistent:
            // a staging error (m / p_f not one per ray): refused, loudly, once (Task 19 review D2; own flag, N3)
            if (not beam_inconsistent_logged_)
                std::printf("CountableBelief: beam ray-set refused — m (%zu) / p_f (%zu) do not match the %zu staged rays\n",
                            f.beam.m.size(), f.beam.p_f.size(), f.beam.endpoints.size());
            beam_inconsistent_logged_ = true;
            return false;
        case bm::Readiness::kUnready:
            // a BeamConfig{} would integrate on the geometric breakpoints only, silently: refuse it, loudly, once
            if (not beam_unready_logged_)
                std::printf("CountableBelief: params.beam was not built by rc::make_beam_config / BeamConfig::make — the staged "
                            "beam rays are NOT used (the LiDAR channel does not measure)\n");
            beam_unready_logged_ = true;
            return false;
    }
    return false;
}

// ─── The smooth beam model's parts (spec 7c.8 a, R6-I1) ─────────────────────────────────────────────────────────
// The model solid's convex parts with their analytic J = ∂(cx, cy, cz, yaw, hx, hy, hz)/∂θ: common/ai_belief/parts_geometry.h
// (K2a), from the same table as sdf_compound.
std::vector<rc::ai::beam::BeamPart> CountableBelief::beam_parts(const CountableBeliefState& s) const
{
    return rc::ai::parts::beam_parts(s.cx, s.cy, s.H, s.w, s.h, s.yaw, parts_table(), params_.span());
}

std::vector<rc::ai::beam::BeamPart> CountableBelief::envelope_parts() const
{
    const auto& s = state();
    return rc::ai::parts::envelope_parts(s.cx, s.cy, s.H, s.w, s.h, s.yaw, parts_table(), params_.span());
}

// K2a-L: the table at the current proportions; n_q = the declared count (the beam parts' Jq columns), 0 for a class with none.
rc::ai::parts::Table CountableBelief::parts_table() const
{
    rc::ai::parts::Table T = params_.parts_table();
    const auto& q = q_now();
    T.q = std::span<const double>(q);
    T.n_q = int(q.size());
    return T;
}

// ─── The shape proportions (K2a-L; persistent_engine.h kProp) ─────────────────────────────────────────────────────────────
Eigen::Matrix<double, 1, 1> CountableEngineModel::proportion_mean() const
{
    const auto& pr = b->params_.shape_proportions;
    return Eigen::Matrix<double, 1, 1>(pr.empty() ? 0.0 : 0.5 * (double(pr[0].lo) + double(pr[0].hi)));
}
Eigen::Matrix<double, 1, 1> CountableEngineModel::proportion_spread() const
{
    const auto& pr = b->params_.shape_proportions;
    return Eigen::Matrix<double, 1, 1>(pr.empty() ? 0.0 : double(pr[0].hi) - double(pr[0].lo));
}
double CountableEngineModel::proportion_extent() const
{
    const auto& s = b->state_;
    return double(s.H) - double(b->params_.span().z0(s.H));
}
Eigen::Matrix<double, 1, 1> CountableEngineModel::proportions() const
{
    const auto& q = b->q_now();
    return Eigen::Matrix<double, 1, 1>(q.empty() ? 0.0 : q[0]);
}
// ⚠ SINGLE-THREAD (review I4): a const hook that WRITES the belief's q through const_cast — the engine's const offer path
// (PersistentEngine::predicted_gain) linearises a hypothetical look at other proportions and restores them on exit (RAII). Safe
// only while one thread owns the belief: the countable's compute thread runs both update() and the offers. Two offers, or an
// offer and an update, on the same belief from different threads race on q.
void CountableEngineModel::set_proportions(const Eigen::Matrix<double, 1, 1>& q) const
{
    auto& v = const_cast<std::vector<double>&>(b->q_now());
    if (not v.empty()) v[0] = q(0);
}
// ∂sdf/∂q by a central difference at the model's FD step (as sdf_jacobian for θ). No slope clamp: a proportion moves a part's z
// boundary by (H − z0)·Δq, so |∂sdf/∂q| ≤ H − z0 by construction. 0 exactly when the class declares no proportion (nothing is
// evaluated: the box classes' arithmetic is untouched).
Eigen::Matrix<float, 1, 1> CountableEngineModel::sdf_jacobian_q(const Eigen::Vector3f& p, const State& s, int prim) const
{
    auto& v = const_cast<std::vector<double>&>(b->q_now());
    if (v.empty()) return Eigen::Matrix<float, 1, 1>::Zero();
    const double q0 = v[0], e = double(b->params_.fd_eps);
    const auto T = b->parts_table();
    const auto span = b->params_.span();
    rc::ai::parts::CameraBoxRay c;   // EC1: the entry axis held at the base q, as sdf_jacobian
    const bool on_ray = b->view_origin_ and b->camera_ray(p, s, c);
    if (b->view_origin_ and not on_ray) return Eigen::Matrix<float, 1, 1>::Zero();
    const auto piece = rc::ai::parts::sdf_piece(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, span);
    const auto at = [&]()   // the held piece (as sdf_jacobian); the historic difference without CameraVisibility
    {
        if (on_ray)
        {
            float tt = 0.0f, mm = 0.0f;
            (void)rc::ai::parts::camera_box_ray_on(c, *b->view_origin_, p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, span, tt, mm);
            return tt;
        }
        if (not b->params_.camera_visibility) return b->sdf_prim(p, s, prim);
        return rc::ai::parts::sdf_on_piece(piece, p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, span);
    };
    v[0] = q0 + e; const float dp = at();
    v[0] = q0 - e; const float dm = at();
    v[0] = q0;
    return Eigen::Matrix<float, 1, 1>(float((double(dp) - double(dm)) / (2.0 * e)));
}
// EC1: the camera point's weight term (persistent_engine.h point_aux; CountableBelief::camera_aux)
bool CountableEngineModel::point_aux(const Eigen::Vector3f& p, const State& s, int, float& e, Vec6& J, Eigen::Matrix<float, 1, 1>& Jq) const
{
    float jq = 0.0f;
    const bool ok = b->camera_aux(p, s, e, J, &jq);
    Jq(0) = jq;
    return ok;
}

// update() under persistent: the engine's update with the cycle around it. The size summary is unchanged (§7c.1). ω is the
// engine's: it learns from every measured update after the first (camera or LiDAR-only), through the EM statistic of the step,
// which already discounts a correction by how wide the prior was (F1.2; before, camera cycles only, on the raw step).
float CountableBelief::update_persistent_cycle(const CountableFrame& frame)
{
    // The camera mixture's wall component reads the wall shifted by the wall latent's current mean (F1.4, option A); WD1: and
    // turned by its direction mean (the door-clearance prior reads the same wall).
    point_mix_.stage(true_wall(frame.wall), frame.room_polygon);
    // WD1 fix round 3 (birth): the four-face mode prior on the BIRTH seed, before the first update's GN. A seed born from a free
    // placement takes the cloud's principal axis, a quarter turn off on a near-square footprint as often as not; the first update's
    // GN does not cross between modes (a quarter turn is a different basin), so the prior that decides the face toward the wall
    // must act before it, as it does after every update (the MAP adoption at the end of this function). No-op without a wall.
    if (point_mix_.wall().ok and not first_update_done()) resolve_front_geometric();
    sanitize_covariance();
    const Eigen::Matrix<float, 6, 1> before = state_.vec();
    const bool enters_class_prior = not first_update_done();              // CF1: this update's x̄, P̄ are the class prior's
    rc::ai::engine::FrameLatents<N> fl = frame_latents(frame);
    // A point-free frame measures only as a LiDAR-only frame (spec lidar-measures §7b); otherwise it is predict-only.
    fl.lidar_measured = fl.lidar_measured and (fl.camera_measured or frame.lidar_only);
    // TB1 r2 (N1): the camera points of THIS update are scored as ranges along their rays (sdf_camera); cleared after, so the
    // offer's synthesised looks and energies queried outside an update use the nearest-face SDF.
    if (params_.camera_visibility and frame.has_rays)
    {
        // EC1: the soft-silhouette camera term is written for ONE convex solid box (CountableBelief::sdf_prim); refused, not approximated
        if (parts_table().n_model_boxes() != 1)
            throw std::logic_error("Model.CameraVisibility needs the model's solid to be ONE box (the soft-silhouette camera term, EC1); this class has "
                                   + std::to_string(parts_table().n_model_boxes()));
        view_origin_ = frame.cam_origin;
    }
    const float fe = with_engine_mut([&](auto& e) { auto m = model_of(e); return e.update(m, frame, fl); });
    view_origin_.reset();
    if (fl.camera_measured or fl.lidar_measured) ++measured_updates_;
    if ((fl.camera_measured or fl.lidar_measured) and last_gn_converged()) ++absorbed_updates_;   // Fable step 1   // TB1 r3 (R2-2): the fitter's step-bound exemption reads it
    prior_mean_ = before;                                              // the engine's θ predict, as predict_theta_joint
    if (fl.camera_measured and not frame.lidar_only)                   // each relational anchor has entered, once
    {
        if (frame.room_axis_ok) axis_prior_added_ = true;
    }
    sanitize_covariance();
    predict_size_likelihood(fl.q_scale);                               // ET1: the size summary forgets over the same interval
    // CF1: the summary is the posterior with what is not data divided out, read after an update that ABSORBED its data. A GN that
    // did not converge leaves the predicted covariance (the posterior is P̄, the mean held): read then, the division sees the
    // predict's relaxation toward Σ₀ under a held mean (large when the learned volatility e^ω is, predict_theta_on's flagged mean
    // term) as a slope without curvature. Such an update said nothing, so the summary keeps the last absorbed one.
    if ((fl.camera_measured or fl.lidar_measured) and last_gn_converged())
        update_size_likelihood_persistent(frame, enters_class_prior, before);
    else if ((fl.camera_measured or fl.lidar_measured) and not enters_class_prior)
        book_capped_update(frame, before);
    if (std::ranges::any_of(confirmed_, [](const auto& c) { return c.has_value(); }))
        hold_confirmed();                                              // the first update entered the class prior over them
    // CB1: hold the MAP mode. The clearance prior (with the placement mixture) is recomputed from the staged wall every update
    // (front_posterior reports it), but nothing ADOPTED it unless an appearance cue arrived (resolve_front, FrontDetectEnabled):
    // resolve_front_geometric was never called, so a body born in the wrong mode kept it for ever. Adopt the mode the evidence +
    // prior favours here, after the update, from the wall this frame staged (a no-op when the held mode is already the MAP).
    if (point_mix_.wall().ok) resolve_front_geometric();
    // ω is the engine's (F1.2): it learns inside update() from the EM statistic of every measured update after the first.
    return fe;
}

// ─── Footprint second-moment (geometry helper for the optional birth seed) ──────────────────────────

FootprintMoment CountableBelief::footprint_moment(const std::vector<Eigen::Vector3f>& pts,
                                                     float z_lo, float z_hi)
{
    FootprintMoment fm;
    double sx = 0, sy = 0; int n = 0;
    for (const auto& p : pts)
        if (p.z() >= z_lo and p.z() <= z_hi) { sx += p.x(); sy += p.y(); ++n; }
    if (n < 8) return fm;
    const double cx = sx / n, cy = sy / n;
    double xx = 0, yy = 0, xy = 0;
    for (const auto& p : pts)
        if (p.z() >= z_lo and p.z() <= z_hi)
        {
            const double dx = p.x() - cx, dy = p.y() - cy;
            xx += dx * dx; yy += dy * dy; xy += dx * dy;
        }
    xx /= n; yy /= n; xy /= n;
    // 2×2 symmetric inertia eigen-decomposition (closed form).
    const double tr = xx + yy, det = xx * yy - xy * xy;
    const double disc = std::sqrt(std::max(0.0, 0.25 * tr * tr - det));
    const double l1 = 0.5 * tr + disc, l2 = 0.5 * tr - disc;   // l1 ≥ l2
    fm.ok = true; fm.n = n;
    fm.cx = static_cast<float>(cx); fm.cy = static_cast<float>(cy);
    fm.ext_major = static_cast<float>(std::sqrt(std::max(0.0, 12.0 * l1)));   // full extent of uniform rect
    fm.ext_minor = static_cast<float>(std::sqrt(std::max(0.0, 12.0 * l2)));
    fm.phi = static_cast<float>(0.5 * std::atan2(2.0 * xy, xx - yy));
    return fm;
}

// ─── FRONT (door) yaw resolver — sequential Bayes over the discrete door-facing modes ────────────

// ─── Door CLEARANCE prior over the 4 modes (a door cannot open into a wall) ──────────────────────
//
// A bed stands with its BACK against a wall, so its door faces the room — it physically cannot face
// the wall it is attached to. That is geometry the agent already knows (the same wall the flush factor uses),
// and it is the ONLY thing that can resolve a 180° error: rotating the box half a turn swaps front↔back but
// moves nothing the camera can see. The appearance cue is structurally blind here — detect_front needs ≥2
// camera-facing faces and never scores the back one, so for a wall-flush bed viewed head-on it emits
// nothing at all. See [[bed-door-clearance-prior]].
//
// Per candidate mode k (WF1 round 2): the wall-attachment factor's log density of that mode's back face (see below) — the back on
// the wall at the stand-off is the attached density, any other face toward the wall the alternative's. A mid-room bed: every mode
// gets the alternative, and the prior vanishes on its own — continuous, no proximity gate.
//
// ★This is a PRIOR, not evidence: it is recomputed from current geometry wherever the mode is scored and is
// never accumulated into front_acc_. Adding it per cycle would be the same static-evidence repetition that has
// bitten this codebase four times now (see [[existence-policy-unification]]); as a prior it cannot saturate,
// and it silently follows the belief if the fit's yaw or the room polygon changes.
std::array<float, 4> CountableBelief::door_clearance_logprior() const
{
    std::array<float, 4> lp{0.0f, 0.0f, 0.0f, 0.0f};
    if (not point_mix_.wall().ok or params_.door_clearance_gain <= 0.0f)
        return lp;                                   // no room polygon ⇒ nothing to say about clearance
    constexpr float kHalfPi = 0.5f * static_cast<float>(M_PI);
    const auto wrap = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
    // ★FOUR FACES (WD1 fix round 3). Mode k is the body turned k·π/2 (its w ↔ h relabelled on the quarter turns: the SAME box,
    // apply_mode_rotation); which of its faces is the BACK is what the modes differ in.
    // ★WF1 round 2 (review I-A, ruling): ONE coupling, ONE weight. The mode's log prior is the wall-attachment factor's log density of
    // THAT mode's back face — the same factor, segment, room extent and π the wall prior enters (CountableBelief::attachment):
    //     lp_k = −E_k + E_0,   E_k = −log(π S_k N(g_k; s̄, σ_s²)/P + (1 − π L/P)/A)   (the mixture's energy at mode k's back face),
    // in nats, π entering once (inside the mixture). A mode whose back face rests on the segment at the stand-off gets the attached
    // density; every other mode — front to the wall, a side to it, or a back past a stub's end — the alternative's 1/A, equally. So a
    // free-standing body and a body beside a stub's extension get no preference (S → 0, the RC1 B.2 case), and nothing here has a reach
    // scale. Before: gain·π·max_k exp(−(gap_k/reach)²)·cos(front_k, n) on the infinite staged line, reach = AI2WallReachM (0.15 m, hand-set).
    // door_clearance_gain is read only as the on/off switch it is in the fixtures (> 0 on); its magnitude no longer scales nats (flagged).
    // No outline staged (point_polygon_ empty): the factor sends no message — no mode preference from the wall.
    CountableFrame wf;
    wf.wall = point_mix_.wall();
    wf.room_polygon = point_mix_.polygon();
    std::array<double, 4> E{0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 4; ++k)
    {
        CountableBeliefState st = state_;
        st.yaw = wrap(state_.yaw + static_cast<float>(k) * kHalfPi);
        if (k % 2) std::swap(st.w, st.h);
        E[std::size_t(k)] = attachment(st, wf).energy;
    }
    for (int k = 0; k < 4; ++k) lp[std::size_t(k)] = static_cast<float>(E[0] - E[std::size_t(k)]);
    return lp;
}

// WD1 fix round 3: the class SIZE prior's say on the quarter turns. A quarter turn relabels w ↔ h (the same box), so the data are
// indifferent between mode k and the held one; what separates them is which extent the class calls the width:
//     ls_k = log N(w_k; w̄, σ_w²) + log N(h_k; h̄, σ_h²) − (the same for the held labels),  (w_k, h_k) = (h, w) for odd k, 0 for even k,
// the class means and stds of the size prior (prior_footprint_m / _std, depth_mean() / depth_std()). It replaces the fitted-aspect
// switch allowed_modes() (|w − h|/(w + h) > kRectAspect ⇒ quarter turns forbidden), a THRESHOLD on the fitted state: a bed's 0.4 m
// relabel costs hundreds of nats, so it never turns (as before), while a near-square class (nightstand 0.51 × 0.51) is free to.
std::array<float, 4> CountableBelief::size_label_logprior() const
{
    std::array<float, 4> ls{0.0f, 0.0f, 0.0f, 0.0f};
    const float sw = params_.prior_footprint_std, sh = params_.depth_std();
    if (not (sw > 0.0f and sh > 0.0f)) return ls;
    const float mw = params_.prior_footprint_m, mh = params_.depth_mean();
    const auto nll = [&](float w, float h) { return 0.5f * ((w - mw) * (w - mw) / (sw * sw) + (h - mh) * (h - mh) / (sh * sh)); };
    const float d = nll(state_.w, state_.h) - nll(state_.h, state_.w);
    ls[1] = ls[3] = d;
    return ls;
}

std::array<float, 4> CountableBelief::mode_logprior() const
{
    const auto lp = door_clearance_logprior();
    const auto ls = size_label_logprior();
    return {lp[0] + ls[0], lp[1] + ls[1], lp[2] + ls[2], lp[3] + ls[3]};
}

// Adopt whichever door mode the accumulated appearance evidence PLUS the clearance prior favours, with no new
// appearance cue required. Called every cycle so the geometry alone can correct a bed whose door faces its
// own wall — the case detect_front can never report on. Returns true if the belief was rotated.
bool CountableBelief::resolve_front_geometric()
{
    if (params_.symmetric) return false;   // K2c: every mode is the same body — nothing to resolve
    const auto lp = mode_logprior();   // WD1 fix round 3: the four-face wall prior + the size prior's label term (no allowed-mode switch)
    int kbest = 0;
    float best = front_acc_[0] + lp[0];
    for (int k = 1; k < 4; ++k)
        if (front_acc_[k] + lp[k] > best) { best = front_acc_[k] + lp[k]; kbest = k; }
    if (kbest == 0)
        return false;
    apply_mode_rotation(kbest);
    const std::array<float, 4> old = front_acc_;    // re-baseline so the adopted mode becomes index 0
    for (int m = 0; m < 4; ++m)
        front_acc_[m] = std::clamp(old[(m + kbest) % 4] - old[kbest], -6.0f, 6.0f);
    return true;
}

// WF1 r3 (re-review M4): relabel what carries the labels when the engine's capped update kept a move against the prior's k-th
// symmetry image — the front evidence re-baselined to the new held mode (as resolve_front_geometric after an adoption) and, on a
// quarter turn, the size summary's w ↔ h. The state, Σ and the engine's joint are already in the new labels (the engine did them).
void CountableBelief::relabel_labels(int k)
{
    const std::array<float, 4> old = front_acc_;    // the same re-baseline as an adoption (resolve_front_geometric, its clamp)
    for (int m = 0; m < 4; ++m) front_acc_[std::size_t(m)] = std::clamp(old[std::size_t((m + k) % 4)] - old[std::size_t(k % 4)], -6.0f, 6.0f);
    turn_confirmed(k);
    if (k % 2)
    {   // as apply_mode_rotation: the class prior's mean and the data summary relabel w ↔ h with the state
        std::swap(prior_mean_(3), prior_mean_(4));
        size_lik_.mean.tail<2>().reverseInPlace();
        size_lik_.eta.tail<2>().reverseInPlace();
        nd_eta_.tail<2>().reverseInPlace(); nd_info_.row(1).swap(nd_info_.row(2)); nd_info_.col(1).swap(nd_info_.col(2));
        size_lik_.info.row(1).swap(size_lik_.info.row(2));
        size_lik_.info.col(1).swap(size_lik_.info.col(2));
    }
}

// Adopt door mode k: rotate yaw + (for a 90°/270° swap) relabel w↔h and swap the matching Σ / prior rows+cols.
void CountableBelief::apply_mode_rotation(int k)
{
    constexpr float kHalfPi = 0.5f * static_cast<float>(M_PI);
    const auto wrap = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
    state_.yaw = wrap(state_.yaw + static_cast<float>(k) * kHalfPi);
    turn_confirmed(k);
    if (k == 1 or k == 3)
    {
        std::swap(state_.w, state_.h);                 // width (idx 3) ↔ depth (idx 4) relabel
        Sigma_.row(3).swap(Sigma_.row(4));
        Sigma_.col(3).swap(Sigma_.col(4));
        std::swap(prior_mean_(3), prior_mean_(4));
        // the persistent joint state relabels with θ: w, h of θ and of every 6-sized latent block (b_cam, b_L, u_cam, u_L, s_cam,
        // s_L); e and ℓ are room-frame, untouched (a no-op before the joint is seeded)
        with_engine_mut([](auto& e) { e.permute_theta({0, 1, 2, 4, 3, 5}); });
        size_lik_.mean.tail<2>().reverseInPlace();                       // the data summary relabels with the state
        size_lik_.eta.tail<2>().reverseInPlace();
        nd_eta_.tail<2>().reverseInPlace(); nd_info_.row(1).swap(nd_info_.row(2)); nd_info_.col(1).swap(nd_info_.col(2));
        size_lik_.info.row(1).swap(size_lik_.info.row(2));
        size_lik_.info.col(1).swap(size_lik_.info.col(2));
    }
}

// ─── Likelihood-only size summary ────────────────────────────────────────────────────────────────────────────────────
// The posterior holds the class size prior (accumulate_extra 2 and 2a), added to the data information EVERY frame. To score
// the shape against the class without counting that prior twice, redo the data accumulation at the converged state with
// those two blocks off, saturate it with this frame's common-mode (as ai::update does), marginalise the pose out by a Schur
// complement, and fold the (H, w, h) frame summary into a parallel recursion that forgets exactly as the belief does.
void CountableBelief::update_size_likelihood(const CountableFrame& frame)
{
    using Mat6 = Eigen::Matrix<float, 6, 6>;
    using Vec6 = Eigen::Matrix<float, 6, 1>;
    using Mat3d = Eigen::Matrix3d;
    using Vec3d = Eigen::Vector3d;
    using Mat6d = Eigen::Matrix<double, 6, 6>;
    using Vec6d = Eigen::Matrix<double, 6, 1>;
    const float sig2 = sigma2();

    const CountableBeliefState s = state_;

    // DOUBLE throughout: the raw size information is ~4e5 and the Schur remainder along an unobserved depth ~0.2, so float
    // cancellation would invent 5-14 information units per frame (and an indefinite J). Only the stored summary is float.
    Mat6d Id = Mat6d::Zero(); Vec6d bd = Vec6d::Zero();
    for (std::size_t i = 0; i < frame.points.size(); ++i)          // the same accumulation as ai::update's lambda
    {
        const float R = (i < frame.R.size() and frame.R[i] > 0.0f) ? frame.R[i] : sig2;
        const auto  r = responsibilities(frame.points[i], s, R);
        const float w = r[0] / R;
        if (w < 1e-6f) continue;
        const double d = sdf_prim(frame.points[i], s, 0);
        const Vec6d  J = sdf_jacobian(frame.points[i], s, 0).cast<double>();
        Id.noalias() += double(w) * (J * J.transpose());
        bd.noalias() += -double(w) * J * d;
    }
    {   // the extras (data or structure, small) in float, size prior blocks off; RAII restores the switch
        Mat6 Ie = Mat6::Zero(); Vec6 be = Vec6::Zero();
        struct Off { bool& f; explicit Off(bool& x) : f(x) { f = true; } ~Off() { f = false; } } off(size_prior_off_);
        accumulate_extra(s, frame, Ie, be);
        Id += Ie.cast<double>(); bd += be.cast<double>();
    }

    const Vec6 sc = common_mode_inv_diag(frame);

    // pseudo-inverse on eigenvalues > 1e-6 · max: an unobserved direction stays unobserved instead of exploding
    const auto pinv = [](const Mat3d& M) -> Mat3d
    {
        const Eigen::SelfAdjointEigenSolver<Mat3d> es(0.5 * (M + M.transpose()));
        const double top = es.eigenvalues().cwiseAbs().maxCoeff();
        Vec3d inv = Vec3d::Zero();
        for (int k = 0; k < 3; ++k) if (es.eigenvalues()(k) > 1e-6 * top and es.eigenvalues()(k) > 0.0) inv(k) = 1.0 / es.eigenvalues()(k);
        return es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();
    };

    // ORDER MATTERS: marginalise the pose out of the RAW data information FIRST, then apply the common-mode cap in the
    // 3-D size subspace. Saturating the 6x6 first (as ai::update does for the posterior) caps EVERY direction the data
    // touches at ~Scinv (Id is 1e4..1e6 against Scinv ~2.5e3), flattens the pose-size cross terms to ~0, and the Schur
    // then removes nothing: a depth the view cannot see would keep as much information as one it can. Marginalising
    // first leaves a rank-deficient J exactly where the geometry is degenerate (a front face fixes the face, not the
    // depth behind it). No regulariser on the pose block (any pose precision taken from Sigma_ already contains the
    // class prior through the cy-h coupling): pseudo-inverse instead. Select (H, w, h) = (2, 3, 4); pose = (cx, cy, yaw).
    constexpr int S[3] = {2, 3, 4}, P[3] = {0, 1, 5};
    Mat3d Iss, Isp, Ipp; Vec3d bs, bp;
    for (int a = 0; a < 3; ++a)
    {
        bs(a) = bd(S[a]); bp(a) = bd(P[a]);
        for (int b = 0; b < 3; ++b) { Iss(a, b) = Id(S[a], S[b]); Isp(a, b) = Id(S[a], P[b]); Ipp(a, b) = Id(P[a], P[b]); }
    }
    const Mat3d Ppinv = pinv(Ipp);
    Mat3d J = Iss - Isp * Ppinv * Isp.transpose();
    J = 0.5 * (J + J.transpose());
    Vec3d g = bs - Isp * Ppinv * bp;
    {   // the common-mode cap, in the size subspace (ai::saturate's Woodbury form, in double)
        Mat3d Sc = Mat3d::Zero(); for (int a = 0; a < 3; ++a) Sc(a, a) = sc(S[a]);
        const Mat3d ScM = Sc * (J + Sc).inverse();
        Mat3d Je = Sc - ScM * Sc;
        g = ScM * g;
        J = 0.5 * (Je + Je.transpose());
    }

    const Vec3d theta_s(s.H, s.w, s.h);
    const Vec3d mean_frame = theta_s + pinv(J) * g;

    // ★AN EXTENT THE CLOUD DOES NOT SPAN CARRIES NO INFORMATION (final review C1, 2026-11-14). The Schur complement above
    // removes the pose-size degeneracy only in exact geometry. The FD, slope-clamped SDF Jacobians at a linearisation
    // point whose depth came from the class prior leave a residual information on that depth even noise-free (a front
    // face seen alone gave ~230 /m² on h, and the summary's depth then FOLLOWED the prior depth: 1.0/2.1/3.0 → 0.94/2.04/
    // 2.94), so the prior came back in through the linearisation point. The model's own identifiability statistic says
    // how much of each footprint extent the cloud spans (the fraction of points clearly on both sides of the centre,
    // the same statistic the fit's depth-observability block uses): scale the frame's information along each body axis
    // by it — w (local x) by t_x, h (local y) by t_y, H untouched, cross terms by the geometric mean (D J D with
    // D = diag(1, √t_x, √t_y)). The frame MEAN stays the unscaled data solve: only the confidence in it is reduced, so
    // a half-seen extent counts half, and nothing is gated. Cost if wrong: a genuinely seen depth is slightly
    // under-counted on partial views.
    const double t_x = two_sided_fraction(s, frame, true);    // in [0, 1] by construction
    const double t_y = two_sided_fraction(s, frame, false);
    const Vec3d D(1.0, std::sqrt(t_x), std::sqrt(t_y));
    J = D.asDiagonal() * J * D.asDiagonal();

    // a non-finite frame (degenerate Schur, NaN point) is skipped: it must never poison the stored summary
    if (not (J.allFinite() and mean_frame.allFinite()))
        return;

    // fold the frame into the recursion (the forgetting is predict_size_likelihood, run before this on every cycle).
    // J is PSD in exact arithmetic; drop numerically negative eigenvalues so rounding cannot subtract information.
    {
        const Eigen::SelfAdjointEigenSolver<Mat3d> es(J);
        const Vec3d ev = es.eigenvalues().cwiseMax(0.0);
        J = es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
    }
    // FX1: the frame's information in nominal looks, as the engine's camera channel (CountableFrame::look_weight; 1 = BASE)
    if (frame.look_weight != 1.0f) J *= double(frame.look_weight);
    Mat3d info = size_lik_.info.cast<double>();
    const Vec3d eta = info * size_lik_.mean.cast<double>() + J * mean_frame;
    info += J;
    size_lik_.info = info.cast<float>();
    size_lik_.mean = (pinv(info) * eta).cast<float>();
}

// ─── CF1: the persistent path's size summary: the posterior with what is not data divided out ───────────────────────────────
// The flag-off path's summary (update_size_likelihood) re-derives each frame's size information from the camera points alone, at
// the posterior, through its own Schur / common-mode / two-sided treatment, and folds the frame's one-step data mode in. On the
// persistent engine that is a DIFFERENT model from the one the posterior was formed with (no LiDAR, no shared camera offset, no
// foreign boxes, no beams), and on real clouds its per-frame mode is ill-posed: replayed over 91 chair-sized live posteriors it
// scored 3 real chairs below 0 (tour6 chair_321 Λ ≈ −14), and CM1's cloud-box linearisation made it 7 (chair_110 −49).
// Here the summary is the likelihood the ENGINE used: the (H, w, h) marginal of the posterior, N(z, Σ), is
//   (non-data terms) × (data likelihood), so the likelihood is, in canonical form,
//   D = Σ⁻¹ − Λ_nd,   η = Σ⁻¹z − η_nd
// with the non-data terms, each named:
//   (i)   the CLASS PRIOR, N(μ₀, Σ₀) on (H, w, h) (persistent_engine.h: x̄ = class_prior_mean, P̄ = prior_cov_diag, entered once; the
//         engine's OU predict is stationary at Σ₀, so it is the same prior at every later update);
//   (ii)  the SHORT-HEIGHT prior (accumulate_short_height, fixed precision), entered once with it (HP1): its quadratic at the mode of
//         the update that entered it.
// ⚠ NOT DIVIDED, measured (flagged): (iii) the FOOTPRINT pseudo-prior of an unobserved extent (accumulate_footprint, anchor off:
//   depth_unobs_precision·(1 − two-sided) toward the class footprint, every camera update). It is a camera-channel term: it
//   constrains θ + the camera's PERSISTENT shared offset (b_cam + u_cam + s_cam), so its share of the θ-posterior is not separable
//   per frame. Two divisions were tried on the 91 chair-sized live replays and both were worse than leaving it in:
//     · its raw precision, per frame: removes more than the posterior holds (chair_90: the w, h summary went indefinite, Λ −1.1 on a
//       0.481 × 0.510 ± 0.012 chair);
//     · its share after the offset is marginalised, eff(J) = J (I + Pc J)⁻¹, per frame, accumulated: the offset is the SAME across
//       frames, so per-frame shares over-count; on a long one-sided view they summed to the posterior's own h information and the
//       division read a slope without curvature (chair_40: h's likelihood mean −7.0, Λ −237; 26/91 trajectories below −5, 8 final
//       values below 0, against 3/91 and 0 with it left in).
//   Left in, it acts as data only along an extent the cloud does not span (1 − two-sided), pulling toward the class footprint: it
//   biases Λ toward the class there. Separating it needs the engine to carry it as its own channel.
// Everything else is data: the camera points (offsets marginalised), the LiDAR rays, the observed top.
// ⚠ NOT DIVIDED (flagged): the size MIXTURE's first-update terms (tables only) and the wall latent's once-entered priors (pose; they
// reach h only through the pose–depth coupling).
// The summary is RECOMPUTED from the posterior on every measured update, not accumulated per update: per-update increments
// (Σ⁻¹_post − P̄⁻¹, Σ⁻¹_post z − P̄⁻¹x̄) were tried and read every move of the mode that carried no new information (a GN
// relinearisation, the shared offset re-estimated) as a likelihood slope without curvature; summed, η random-walked (replay
// chair_40: h's likelihood mean −4.9, Λ −4417 transiently, against 6.2 for the division). The evidence is read in canonical form
// (class_log_evidence), so a weakly informed direction is never inverted.
void CountableBelief::update_size_likelihood_persistent(const CountableFrame& frame, bool enters_class_prior, const Eigen::Matrix<float, 6, 1>& before)
{
    using Mat3d = Eigen::Matrix3d;
    using Vec3d = Eigen::Vector3d;
    constexpr int S[3] = {2, 3, 4};                      // (H, w, h) in θ
    const Vec3d z(double(state_.H), double(state_.w), double(state_.h));
    if (enters_class_prior)
    {   // (ii), at this update's mode
        nd_info_.setZero(); nd_eta_.setZero();
        Eigen::Matrix<float, 6, 6> In = Eigen::Matrix<float, 6, 6>::Zero();
        Eigen::Matrix<float, 6, 1> bn = Eigen::Matrix<float, 6, 1>::Zero();
        accumulate_short_height(state_, In, bn, /*fixed_precision*/ true);
        for (int a = 0; a < 3; ++a)
        {
            double gz = double(bn(S[a]));
            for (int b = 0; b < 3; ++b) { nd_info_(a, b) += double(In(S[a], S[b])); gz += double(In(S[a], S[b])) * z(b); }
            nd_eta_(a) += gz;
        }
    }
    // (i) + the posterior
    const Eigen::Matrix<float, 6, 1> p0 = prior_cov_diag();
    Mat3d Sig;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) Sig(a, b) = Sigma_(S[a], S[b]);
    const Eigen::LDLT<Mat3d> ls(0.5 * (Sig + Sig.transpose()));
    if (ls.info() != Eigen::Success or not (ls.vectorD().minCoeff() > 0.0)) return;   // a non-PD marginal: no statement this update
    const Mat3d Lpost = ls.solve(Mat3d::Identity());
    Mat3d L0 = Mat3d::Zero();
    for (int a = 0; a < 3; ++a) L0(a, a) = p0(S[a]) > 0.0f ? 1.0 / double(p0(S[a])) : 0.0;
    const auto mu0 = model().class_prior_mean(CountableBeliefState::from_vec(before), frame);   // (H, w, h): the class's, seed-free
    Mat3d D = Lpost - L0 - nd_info_;
    const Vec3d eta = Lpost * z - L0 * Vec3d(mu0(2), mu0(3), mu0(4)) - nd_eta_;
    D = 0.5 * (D + D.transpose());
    if (not (D.allFinite() and eta.allFinite())) return;
    size_lik_.canonical = true;
    size_lik_.info = D.cast<float>();
    size_lik_.eta  = eta.cast<float>();
    {   // the mean, a READING for the summary's other consumers (height_evidence, the fitter's log): D⁺η on the PSD part, the
        // posterior's value along a direction the data do not inform
        const Eigen::SelfAdjointEigenSolver<Mat3d> es(D);
        Vec3d inv = Vec3d::Zero();
        for (int k = 0; k < 3; ++k) if (es.eigenvalues()(k) > 0.0) inv(k) = 1.0 / es.eigenvalues()(k);
        const Vec3d m = es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose() * eta;
        const Mat3d Pin = es.eigenvectors() * Vec3d((inv.array() > 0.0).cast<double>()).asDiagonal() * es.eigenvectors().transpose();
        size_lik_.mean = (Pin * m + (Mat3d::Identity() - Pin) * z).cast<float>();
    }
}

// A CAPPED update (the GN stopped at its iteration cap) keeps the mean it reached and reports the prior's spread about it: the
// posterior (Σ, z) changed and no information was absorbed. That change is not data, so it is booked with what the division takes
// out: nd = posterior − Σ₀ − (the data summary, unchanged). Without it the next converged update divides only the class prior, and
// the mean the capped ones had moved reads as data of almost no precision — a slope without curvature (12-27, class_flip_replay_test:
// Λ −5 on a chair; −2182 at worst on the tour recordings). A capped FIRST update books nothing: the class prior enters again at the next.
// ⚠ Approximation (flagged): nd is then fixed, as (ii) is, while the posterior goes on forgetting.
void CountableBelief::book_capped_update(const CountableFrame& frame, const Eigen::Matrix<float, 6, 1>& before)
{
    constexpr int S[3] = {2, 3, 4};                      // (H, w, h) in θ
    const Eigen::Matrix<float, 6, 1> p0 = prior_cov_diag();
    Eigen::Matrix3d Sig, L0 = Eigen::Matrix3d::Zero();
    for (int a = 0; a < 3; ++a)
    {
        for (int b = 0; b < 3; ++b) Sig(a, b) = Sigma_(S[a], S[b]);
        L0(a, a) = p0(S[a]) > 0.0f ? 1.0 / double(p0(S[a])) : 0.0;
    }
    const Eigen::LDLT<Eigen::Matrix3d> ls(0.5 * (Sig + Sig.transpose()));
    if (ls.info() != Eigen::Success or not (ls.vectorD().minCoeff() > 0.0)) return;
    const Eigen::Matrix3d Lpost = ls.solve(Eigen::Matrix3d::Identity());
    const auto mu0 = model().class_prior_mean(CountableBeliefState::from_vec(before), frame);
    nd_info_ = Lpost - L0 - size_lik_.info.cast<double>();
    nd_eta_  = Lpost * Eigen::Vector3d(state_.H, state_.w, state_.h) - L0 * Eigen::Vector3d(mu0(2), mu0(3), mu0(4)) - size_lik_.eta.cast<double>();
}

// Forget exactly as the belief does: info <- (info^-1 + Q)^-1 with Q = q_scale*diag(Q_s), in the inverse-free form
// (I + info*Q)^-1 * info. A null direction stays null (a pseudo-inverse round trip would turn "no information" into 1/q),
// and Q = 0 leaves the information untouched (no 1/Q anywhere). Double inside; float stored.
void CountableBelief::predict_size_likelihood(float q_scale)
{
    if (not (q_scale > 0.0f)) return;
    if (size_lik_.info.norm() == 0.0f or size_lik_.canonical) return;   // the persistent summary is recomputed from the posterior
    const Eigen::Matrix<float, 6, 1> q = process_noise_diag();
    Eigen::Matrix3d Q = Eigen::Matrix3d::Zero();
    for (int a = 0; a < 3; ++a) Q(a, a) = double(q_scale) * double(q(2 + a));
    const Eigen::Matrix3d info = size_lik_.info.cast<double>();
    const Eigen::Matrix3d F    = (Eigen::Matrix3d::Identity() + info * Q).inverse();
    const Eigen::Matrix3d out  = F * info;
    size_lik_.info = (0.5 * (out + out.transpose())).cast<float>();
}

// Fold one appearance FrontCue into the door-mode accumulator and adopt the argmax mode. See the header.
bool CountableBelief::resolve_front(const FrontCue& cue, float evidence_weight)
{
    if (params_.symmetric) return false;   // K2c: no front to find — every mode is the same body
    constexpr float kHalfPi    = 0.5f * static_cast<float>(M_PI);
    // Clamp each accumulated mode-evidence to ±kFrontClamp so a long confident run cannot drive the accumulator
    // arbitrarily deep and make the belief unable to RECANT when the bed is physically turned. ≈6 nats ≈ a
    // 400:1 odds — decisive but recoverable. Mirrors ChairBelief's ±6 flip clamp.
    constexpr float kFrontClamp = 6.0f;
    const float w = std::clamp(evidence_weight, 0.0f, 1.0f) * std::clamp(cue.confidence, 0.0f, 1.0f);
    if (w <= 1e-4f)
        return false;   // no confident evidence this cue → leave the accumulator (and the belief) untouched

    const auto wrap = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
    const Eigen::Vector2f cue_dir(std::cos(cue.bearing_rad), std::sin(cue.bearing_rad));

    // ★NOVELTY: charge the OBSERVER-bearing bin, so a repeated look from the same place cannot keep voting.
    // The same discipline ChairBelief::flip_acc_ already applies.
    //
    // ★★AND AN UNKNOWN VIEWPOINT FAILS CLOSED. This used to read `if (isfinite(view_bearing)) {...}` with the
    // NaN case falling through at FULL weight — labelled "keeps the legacy behaviour rather than silently
    // changing it", which is exactly backwards: it is the one branch where we CANNOT tell a fresh view from
    // the same view repeated, and it handed out the discovery rate. That is fail-OPEN, the same shape as the
    // gates invariant II condemns, and it bites precisely when the pose chain is unavailable — i.e. when
    // registration is least trustworthy.
    //
    // With the viewpoint unknown the honest charge is the one we would make for a REPEAT, so we attribute the
    // look to the bin we have already spent the most on. That also makes the branch self-limiting: successive
    // unknown-viewpoint cues deplete that same bin, novelty decays toward 0, and a broken pose chain can no
    // longer feed the accumulator indefinitely. Known and unknown now share one code path — only the choice
    // of BIN differs, which is the only thing the two cases actually disagree about.
    constexpr int B = kFrontViewBins;
    int bin = 0;
    if (std::isfinite(cue.view_bearing_rad))
    {
        const float span = 2.0f * static_cast<float>(M_PI) / static_cast<float>(B);
        const float wrapped = std::atan2(std::sin(cue.view_bearing_rad), std::cos(cue.view_bearing_rad));
        bin = std::clamp(static_cast<int>(std::floor((wrapped + static_cast<float>(M_PI)) / span)), 0, B - 1);
    }
    else
        bin = static_cast<int>(std::distance(front_view_spent_.begin(),
                               std::max_element(front_view_spent_.begin(), front_view_spent_.end())));
    const float budget    = std::max(1e-3f, front_view_budget_);
    const float remaining = std::max(0.0f, budget - front_view_spent_[bin]);
    const float novelty   = remaining / (remaining + budget);
    const float w_eff     = w * novelty;
    front_view_spent_[bin] += w_eff;   // charge the bin what this frame actually contributed

    // Accumulate evidence for EVERY candidate: the alignment of that mode's door normal (local −Y rotated by the
    // candidate yaw ψ_k) with the observed door bearing. Door local −Y ⇒ room dir R(ψ)·(0,−1)=(sinψ,−cosψ).
    //
    // ★Accumulate even for modes that are not currently ADOPTABLE. `allowed` reflects the footprint's present
    // rectangularity, which changes as the fit converges — a bed births elongated (live: |w−h|/(w+h)=0.47 at
    // cyc26, so only {0,180} were allowed) and squares up later. `continue`-ing here THREW AWAY every observation
    // of the true door while the box happened to be elongated, so by the time all four modes became adoptable the
    // evidence for the right one had never been recorded. Adoption is still restricted below; only the bookkeeping
    // is unconditional. See [[bed-door-mode-lock]].
    for (int k = 0; k < 4; ++k)
    {
        const float psi = wrap(state_.yaw + static_cast<float>(k) * kHalfPi);
        const Eigen::Vector2f front_dir(std::sin(psi), -std::cos(psi));
        front_acc_[k] += w_eff * front_dir.dot(cue_dir);
    }

    // ★Re-baseline on the INCUMBENT, then clamp. The accumulator is a log-odds RATIO against the currently held
    // mode, so what must stay bounded is the DIFFERENCE between modes, not each mode's absolute score.
    // Previously every entry was clamped independently to ±kFrontClamp: a static view re-adding the same w each
    // frame drove the incumbent front_acc_[0] to +6, and since a challenger is bounded by the SAME clamp and must
    // be STRICTLY greater to win, 6.0 > 6.0 is false ⇒ the mode could NEVER change again. Live: front_conf pinned
    // at 0.996 (= softmax of exactly [+6,0,−6,0]) for thousands of cycles while the cue said "door is 90° from
    // where you think", and the bed stayed a quarter-turn off. Same defect family as
    // [[chair-flip-acc-repetition-defect]]. With the incumbent held at 0, a challenger can always overtake it,
    // and recanting — the reason the clamp exists — actually works.
    const float base = front_acc_[0];
    for (float& a : front_acc_)
        a = std::clamp(a - base, -kFrontClamp, kFrontClamp);

    // Score = accumulated APPEARANCE evidence + the geometric CLEARANCE prior (a door cannot open into the wall
    // this bed is attached to). Same currency (nats), so they simply add; the prior is recomputed here rather
    // than accumulated, so it never saturates.
    const auto lp = mode_logprior();   // WD1 fix round 3: the four-face wall prior + the size prior's label term
    int kbest = 0;
    float best = front_acc_[0] + lp[0];
    for (int k = 1; k < 4; ++k)
        if (front_acc_[k] + lp[k] > best) { best = front_acc_[k] + lp[k]; kbest = k; }
    if (kbest == 0)
        return false;   // current believed door direction still best-explained by appearance + clearance

    apply_mode_rotation(kbest);
    const std::array<float, 4> old = front_acc_;    // re-baseline so the new current mode (old kbest) is index 0
    for (int m = 0; m < 4; ++m)
        front_acc_[m] = std::clamp(old[(m + kbest) % 4] - old[kbest], -kFrontClamp, kFrontClamp);
    return true;
}

// Posterior over the 4 front modes = softmax(front_acc_) with disallowed modes zeroed.
std::array<float, 4> CountableBelief::front_posterior() const
{
    if (params_.symmetric) return {1.0f, 0.0f, 0.0f, 0.0f};   // K2c: the four modes are one body (a point mass on the held one)
    const auto lp = mode_logprior();   // the SAME score resolve_front decides on (evidence + the four-face prior + size labels)
    std::array<float, 4> s{};
    for (int k = 0; k < 4; ++k) s[k] = front_acc_[k] + lp[k];
    std::array<float, 4> p{};
    const float mx = *std::max_element(s.begin(), s.end());
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) { p[k] = std::exp(s[k] - mx); sum += p[k]; }
    for (float& v : p) v /= sum;
    return p;
}

float CountableBelief::front_confidence() const
{
    const auto p = front_posterior();
    return *std::max_element(p.begin(), p.end());
}

int CountableBelief::front_mode() const
{
    const auto p = front_posterior();
    return static_cast<int>(std::distance(p.begin(), std::max_element(p.begin(), p.end())));
}

// NI1 v2 (ruling R12; spec 2026-12-11 object non-interpenetration, "The model"): the published pose. For every neighbour that is a pair
// (rc::interp::ni_pair: another class, not one of this instance's supports, its solid known) its solid at its PUBLISHED pose (top =
// z0 + H, a hanging one translating with it), held fixed; this object's own solid over the vertical span's body band (a hanging class's
// underside follows H at every evaluated H). θ̂ and P the DATA-ONLY mean and within-mode covariance Σ (not the front-mode marginal: the
// published yaw std stays covariance_reported()'s, unchanged), σ_s = Model.ModelSigmaM.
rc::interp::Projection CountableBelief::project_published(std::span<const rc::ai::beam::ForeignBox> neighbours,
                                                          std::span<const std::uint64_t> support_ids,
                                                          rc::interp::ProjectionMemo* memo) const
{
    using V6 = Eigen::Matrix<double, 6, 1>;
    const CountableBeliefParams& P = params_;
    V6 th;
    th << double(state_.cx), double(state_.cy), double(state_.H), double(state_.w), double(state_.h), double(state_.yaw);
    if (not P.non_interpenetration or neighbours.empty() or not (P.model_sigma_m > 0.0f))
    {
        rc::interp::Projection out;
        out.theta = th;
        return out;
    }
    std::vector<rc::interp::FixedNeighbour> fixed;
    for (const auto& nb : neighbours)
    {
        if (not rc::interp::ni_pair(P.concept_class, nb, support_ids, nb.id)) continue;
        V6 tn;
        tn << double(nb.c.x()), double(nb.c.y()), double(nb.z0) + double(nb.H), double(nb.w), double(nb.h), double(nb.yaw);
        fixed.push_back(rc::interp::fixed_neighbour(tn, rc::interp::table_of(nb), rc::interp::neighbour_base(nb)));
    }
    const auto& sp = P.span();
    const rc::interp::ZBase own_z0 = sp.hangs() ? rc::interp::ZBase::hanging(double(sp.extent_m)) : rc::interp::ZBase(sp.z0(double(state_.H)));
    // NI1 follow-up 1: the outline-variant parts' disc probability at the DATA-ONLY size, an input of the solve like the yaw
    auto T = parts_table();
    T.round_p = rc::manifest::round_share(P.size_mixture, {th(2), th(3), th(4)});
    if (memo) return rc::interp::project(th, Sigma_.cast<double>(), T, own_z0, fixed, double(P.model_sigma_m), *memo);
    return rc::interp::project(th, Sigma_.cast<double>(), T, own_z0, fixed, double(P.model_sigma_m));
}

// REPORTED yaw variance: within-mode Σ(5,5) + Var_k[Δ_k] under the front posterior (Δ_k = wrapped k·π/2).
float CountableBelief::yaw_marginal_var() const
{
    constexpr float kHalfPi = 0.5f * static_cast<float>(M_PI);
    const auto wrap = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
    const auto p = front_posterior();
    float mean = 0.0f, msq = 0.0f;
    for (int k = 0; k < 4; ++k)
    {
        const float d = wrap(static_cast<float>(k) * kHalfPi);   // ∈ (−π, π]
        mean += p[k] * d; msq += p[k] * d * d;
    }
    return Sigma_(5, 5) + std::max(0.0f, msq - mean * mean);
}

Eigen::Matrix<float, 6, 6> CountableBelief::covariance_reported() const
{
    Eigen::Matrix<float, 6, 6> S = Sigma_;
    S(5, 5) = yaw_marginal_var();
    return S;
}

// ─── "Is this really a bed?" plausibility + soft singleton (mis-detection filter) ────────────────

// Continuous bed-plausibility ∈ (0,1] = product of soft factors. See the header. No hard threshold: the
// mis-detection (elongated / short / poor-fit) is simply poorly explained by the bed shape priors → low score.
float CountableBelief::countable_plausibility(const CountableBeliefState& s, float fe,
                                              const CountableBeliefParams& p)
{
    const float sum_wh   = std::max(1e-4f, s.w + s.h);
    const float aspect   = std::abs(std::abs(s.w - s.h) / sum_wh
                                   - std::abs(p.prior_footprint_m - p.depth_mean())
                                     / std::max(1e-4f, p.prior_footprint_m + p.depth_mean()));   // 0 = the class's own aspect
    const float as       = std::max(1e-4f, p.plaus_aspect_scale);
    const float aspect_ok = std::exp(-(aspect / as) * (aspect / as));

    const float ss       = std::max(1e-4f, p.plaus_size_scale);
    const float dw       = s.w - p.prior_footprint_m, dh = s.h - p.depth_mean();
    const float size_ok  = std::exp(-(dw * dw + dh * dh) / (2.0f * ss * ss));   // footprint near 0.60×0.60

    const float hsoft    = std::max(1e-4f, p.plaus_height_soft);
    const float height_ok = 1.0f / (1.0f + std::exp(-(p.own_height(s.H) - p.plaus_height_min) / hsoft));  // logistic: tall→1 (OF1: own height)

    // The fit_ok term (absolute mean_energy vs a guessed FeRef) was DROPPED — FE varies strongly with view /
    // point-count, so an absolute reference is unreliable and was REJECTING REAL BEDS. The SHAPE factors are
    // the robust bed-vs-not discriminators: on the FITTED box the footprint prior pins w,h≈0.60 (aspect_ok /
    // size_ok ≈1 for a genuine bed), while an elongated / short mis-detection fails aspect and/or height.
    // `fe` stays in the signature (call sites unchanged) but is no longer used.
    (void) fe;
    return std::clamp(aspect_ok * size_ok * height_ok, 0.0f, 1.0f);
}

// Birth-candidate plausibility = P(this cloud is a <class>) on the SAME scale as the class evidence of the fit:
//   logit(π_cls) + Λ_height, with Λ_height = birth_height_log_evidence(robust z-extent of the cloud).
// π_cls is the manifest's label reliability; Λ_height scores the cloud's height as a density under "this class"
// (a mixture over the mattress..headboard range, plus an outlier fraction for mask bleed) against "some other
// furniture" — two-sided, so a 1.9 m blackboard cloud is as improbable as a too-short one. ★A partial mask (a
// front-only ZED view) is a VERTICAL face, so its 2-D footprint is a thin line and aspect/size are MEANINGLESS at
// birth; the z-extent is reliable from any viewpoint, so only height enters here. The footprint is settled later
// by the fit (class_log_evidence). Fewer than 12 points ⇒ the bare prior π_cls (a sparse first glimpse is
// neither rewarded nor punished).
float CountableBelief::candidate_plausibility(const std::vector<Eigen::Vector3f>& pts,
                                                 const CountableBeliefParams& p)
{
    if (pts.size() < 12) return p.class_p_label_true;
    using namespace rc::countable;
    // The cloud's measure of H: floor-anchored, its z-extent (its base is the floor); resting (OF1), its z-extent too (the
    // body's own height above its support, which is what the class height prior states); hanging, its robust top (its extent
    // is the class's fixed canopy, not H).
    const float z_meas = p.span().hangs() ? robust_z_top(pts) : robust_z_extent(pts);
    return class_probability(logit(p.class_p_label_true) +
                             birth_height_log_evidence(z_meas, p.own_shape_prior(), p.birth_height_noise_m,
                                                       p.birth_height_outlier_frac, p.class_alt_std_m));
}

// OF1 Task 7: a resting class's birth plausibility marginalised over the support candidates (see the header). The weights are the
// caller's readout r (by candidate key); the cloud's robust top is scored against each surface's top plus the own height.
float CountableBelief::candidate_plausibility(const std::vector<Eigen::Vector3f>& pts, const CountableBeliefParams& p,
                                              std::span<const rc::countable::support::Candidate> cands,
                                              const rc::countable::support::State& r)
{
    if (not p.span().rests_on() or cands.empty()) return candidate_plausibility(pts, p);
    if (pts.size() < 12) return p.class_p_label_true;
    using namespace rc::countable;
    std::vector<SupportTop> sup;
    sup.reserve(cands.size());
    for (const auto& k : cands)
    {
        const auto it = std::ranges::find(r.r, support::key_of(k), &std::pair<std::uint64_t, float>::first);
        if (it != r.r.end()) sup.push_back({double(it->second), double(k.top_mean), double(k.top_var)});
    }
    return class_probability(logit(p.class_p_label_true) +
                             birth_top_log_evidence(robust_z_top(pts), p.own_shape_prior(), p.birth_height_noise_m,
                                                    p.birth_height_outlier_frac, p.class_alt_std_m, sup));
}

// OF1 Task 7: the bottom face's variance (see the header).
void CountableBelief::add_bottom_face_variance(CountableFrame& f) const
{
    const float v = params_.bottom_face_var();
    if (not (v > 0.0f) or f.points.empty()) return;
    const float sig2 = sigma2();
    const float e = params_.fd_eps;
    const auto T = parts_table();
    auto up = params_.span(), dn = up;
    up.base_m += e; dn.base_m -= e;
    const CountableBeliefState& s = state_;
    const std::size_t n_given = f.R.size();
    f.R.resize(f.points.size());
    for (std::size_t i = 0; i < f.points.size(); ++i)
    {
        const float R = (i < n_given and f.R[i] > 0.0f) ? f.R[i] : sig2;   // the engine's reading of a missing / non-positive R
        const Eigen::Vector3f& p = f.points[i];
        const float g = (rc::ai::parts::sdf(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, up)
                         - rc::ai::parts::sdf(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, dn)) / (2.0f * e);
        f.R[i] = R + g * g * v;
    }
}

// OF1 per-support engines: the base's quadratic for the evidence (see BaseQuad and the header).
void CountableBelief::score_base(const CountableFrame& frame, const CountableFrame& inflated)
{
    const auto [sv, tv, cw] = with_engine([](const auto& e)
    { return std::tuple<Eigen::Matrix<float, 6, 1>, Eigen::Matrix<float, 6, 1>, float>(e.last_evidence_camera_state(), e.last_evidence_state(),
                                                                                   e.last_evidence_camera_weight()); });
    const CountableBeliefState s = CountableBeliefState::from_vec(sv);
    const CountableEngineModel m = model();
    const float sig2 = sigma2();
    const float e = params_.fd_eps;
    const auto T = parts_table();
    // The camera's persistent error displaces the WHOLE solid it sees, bottom face included: the camera sees the base at β + b_H,
    // b_H = the camera latent's vertical component at x̂ (camera state − θ̂, on H). The points are scored against that base; the
    // quadratic is kept in the TRUE base β (its derivatives in β and in β + b_H are the same), linearised at the staged base.
    const float b_true = params_.support_base_m;
    const float b0 = b_true + (sv(2) - tv(2));
    double E_inf = 0.0;   // what the engine's J charged: the inflated R, at the staged base
    for (std::size_t i = 0; i < inflated.points.size(); ++i) E_inf += m.point_energy(inflated.points[i], s, inflated.R[i]);
    params_.support_base_m = b0;
    auto up = params_.span(), dn = up;
    up.base_m += e; dn.base_m -= e;
    const auto sensor_R = [&](std::size_t i) { return (i < frame.R.size() and frame.R[i] > 0.0f) ? frame.R[i] : sig2; };
    double E0 = 0.0, c = 0.0;
    for (std::size_t i = 0; i < inflated.points.size(); ++i)
    {
        const Eigen::Vector3f& p = inflated.points[i];
        const float R0 = sensor_R(i);
        E0 += m.point_energy(p, s, R0);
        const double g = double(rc::ai::parts::sdf(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, up)
                                - rc::ai::parts::sdf(p, s.cx, s.cy, s.H, s.w, s.h, s.yaw, T, dn)) / (2.0 * double(e));
        c += double(responsibilities(p, s, R0)[0]) * g * g / double(R0);
    }
    // ∂E/∂β by a central difference of the same energy on the base (the SDF reads params_.span())
    const auto energy_at = [&](float b)
    {
        params_.support_base_m = b;
        double E = 0.0;
        for (std::size_t i = 0; i < inflated.points.size(); ++i) E += m.point_energy(inflated.points[i], s, sensor_R(i));
        return E;
    };
    const double g = (energy_at(b0 + e) - energy_at(b0 - e)) / (2.0 * double(e));
    params_.support_base_m = b_true;
    const double w = double(cw), b = double(b_true);
    last_point_energy_ = w * E_inf;
    last_base_quad_ = {w * c, w * (g - c * b), w * (E0 - g * b + 0.5 * c * b * b)};
}

// OF1 Task 7: H's data-only evidence (see the header): the H-marginal of the likelihood-only (H, w, h) summary.
std::optional<std::pair<float, float>> CountableBelief::height_evidence() const
{
    const Eigen::Matrix3d I = size_lik_.info.cast<double>();
    const Eigen::Matrix2d Ixx = I.bottomRightCorner<2, 2>();
    const Eigen::Vector2d IxH = I.block<2, 1>(1, 0);
    // pseudo-inverse of the (w, h) block on its positive eigenvalues: an extent the data never spanned carries no information and is
    // not regularised (numerical rank cut at 1e-6 · max, the summary's own, update_size_likelihood)
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(0.5 * (Ixx + Ixx.transpose()));
    const double top = es.eigenvalues().cwiseAbs().maxCoeff();
    Eigen::Vector2d inv = Eigen::Vector2d::Zero();
    for (int k = 0; k < 2; ++k) if (es.eigenvalues()(k) > 1e-6 * top and es.eigenvalues()(k) > 0.0) inv(k) = 1.0 / es.eigenvalues()(k);
    const Eigen::Matrix2d Ixx_pinv = es.eigenvectors() * inv.asDiagonal() * es.eigenvectors().transpose();
    const double lam = I(0, 0) - IxH.dot(Ixx_pinv * IxH);   // H's information with (w, h) marginalised (Schur complement)
    if (not (lam > 0.0) or not std::isfinite(lam)) return std::nullopt;
    return std::pair<float, float>{size_lik_.mean(0), float(1.0 / lam)};
}

// ─── Verification ────────────────────────────────────────────────────────────────────────────────

bool CountableBelief::self_test()
{
    std::mt19937 rng(12345);
    std::normal_distribution<float> noise(0.0f, 0.01f);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f), U01(0.0f, 1.0f);

    CountableBeliefParams P;
    const CountableBeliefState gt{0.20f, -0.30f, 1.75f, 0.70f, 0.60f, 0.30f};   // ground truth (w≠h)

    const float c = std::cos(gt.yaw), sn = std::sin(gt.yaw);
    const auto to_world = [&](float lx, float ly, float lz) -> Eigen::Vector3f
    { return {gt.cx + c * lx - sn * ly, gt.cy + sn * lx + c * ly, lz}; };

    std::vector<Eigen::Vector3f> pts;
    // Four vertical side faces (local x=±w/2 and y=±h/2), sampled over the full height.
    for (int i = 0; i < 1500; ++i)
    {
        const float u = U01(rng), z = U01(rng) * gt.H;
        const int face = i & 3;
        float lx, ly;
        if (face == 0) { lx =  0.5f * gt.w; ly = (u - 0.5f) * gt.h; }
        else if (face == 1) { lx = -0.5f * gt.w; ly = (u - 0.5f) * gt.h; }
        else if (face == 2) { ly =  0.5f * gt.h; lx = (u - 0.5f) * gt.w; }
        else                { ly = -0.5f * gt.h; lx = (u - 0.5f) * gt.w; }
        pts.push_back(to_world(lx + noise(rng), ly + noise(rng), z + noise(rng)));
    }
    // Top face (z = H).
    for (int i = 0; i < 400; ++i)
        pts.push_back(to_world(U(rng) * 0.5f * gt.w, U(rng) * 0.5f * gt.h, gt.H + noise(rng)));
    // Clutter (floor / off-box).
    for (int i = 0; i < 200; ++i)
        pts.push_back({gt.cx + U(rng) * 1.5f, gt.cy + U(rng) * 1.5f, U01(rng) * 0.05f});

    // Seed off-truth (centroid-ish), then run the recursive filter on the same frame several times.
    CountableBeliefState s0{0.0f, 0.0f, 1.4f, 0.5f, 0.5f, 0.15f};
    Eigen::Vector3f sum = Eigen::Vector3f::Zero(); float zmax = 0.0f;
    for (const auto& p : pts) { sum += p; zmax = std::max(zmax, p.z()); }
    s0.cx = sum.x() / pts.size(); s0.cy = sum.y() / pts.size(); s0.H = zmax;

    CountableBelief b(s0, P);
    CountableFrame frame; frame.points = pts;
    for (int it = 0; it < 40; ++it) b.update(frame);

    const auto& s = b.state();
    const auto wrap_pi = [](float a) { return std::remainder(a, static_cast<float>(M_PI)); };  // box: yaw mod π
    const float dyaw = std::abs(wrap_pi(s.yaw - gt.yaw));

    const bool ok =
        std::abs(s.cx - gt.cx) < 0.05f and
        std::abs(s.cy - gt.cy) < 0.05f and
        std::abs(s.H  - gt.H)  < 0.08f and
        std::abs(s.w  - gt.w)  < 0.10f and
        std::abs(s.h  - gt.h)  < 0.10f and
        dyaw < 0.10f;

    std::printf("CountableBelief::self_test [full-cloud] %s  cx=%.3f cy=%.3f H=%.3f w=%.3f h=%.3f yaw=%.3f (gt %.3f)\n",
                ok ? "PASS" : "FAIL", s.cx, s.cy, s.H, s.w, s.h, s.yaw, gt.yaw);

    // ── (a) WALL-FLUSH under a PARTIAL (front-only) view ─────────────────────────────────────────────
    // A bed back-against a wall along y=0 (interior on +y). Its back face is at y=0, centre at cy=+h/2.
    // We observe ONLY the FRONT face (the back is occluded by the wall, the tall top is unseen from the
    // floor) — so depth `h` is unconstrained by points. The seed has the front face on the data but a too-deep
    // box whose back is buried 0.25 m INSIDE the wall. The wall-flush factor (+ footprint prior) must shrink
    // depth to ≈0.60 and pull the back face flush to y=0, WITHOUT any point ever touching the back face.
    // WF1: the back is the state's local +Y face, so a box backed onto the wall y = 0 (room on +y) is held at yaw π.
    constexpr float kPiWall = static_cast<float>(M_PI);
    // WF1 round 1 (review minor): the wall cases exercise the attachment factor — a bed-like class with π = 0.9 (π = 0 sends no message)
    P.wall_flush_prior = 0.90f;
    const auto front_only_cloud = [&](const CountableBeliefState& g)
    {
        std::vector<Eigen::Vector3f> cl;
        const float cy = std::cos(g.yaw), sy = std::sin(g.yaw);
        const auto W = [&](float lx, float ly, float lz) -> Eigen::Vector3f
        { return {g.cx + cy * lx - sy * ly, g.cy + sy * lx + cy * ly, lz}; };
        for (int i = 0; i < 1600; ++i)                       // FRONT face only: local y = −h/2 (WF1: the front is local −Y)
        {
            const float lx = (U01(rng) - 0.5f) * g.w, z = U01(rng) * g.H;
            cl.push_back(W(lx + noise(rng), -0.5f * g.h + noise(rng), z + noise(rng)));
        }
        return cl;
    };

    const CountableBeliefState gtw{0.50f, 0.30f, 1.70f, 0.60f, 0.60f, kPiWall};   // back face flush at y=0
    CountableFrame fw;
    fw.points = front_only_cloud(gtw);
    fw.R.assign(fw.points.size(), P.sigma_base_m * P.sigma_base_m);
    fw.wall.ok = true; fw.wall.p = {0.0f, 0.0f}; fw.wall.n = {0.0f, 1.0f}; fw.wall.sigma_m = 0.02f;

    // Seed: front face correct (cy+h/2 = 0.60) but depth too big ⇒ back face 0.25 m behind the wall.
    CountableBeliefState sw{0.50f, 0.175f, 1.70f, 0.60f, 0.85f, kPiWall};
    CountableBelief bw(sw, P);
    bw.set_room_interior({0.5f, 5.0f});                      // interior on +y ⇒ back face is the −y (wall) face
    for (int it = 0; it < 60; ++it) bw.update(fw);
    const auto& w = bw.state();
    const float back_y   = bw.back_centre(w).y();            // should be ≈0 (flush)
    const bool ok_wall =
        std::abs(back_y)   < 0.04f and                       // back face within 4 cm of the wall
        std::abs(w.h - 0.60f) < 0.10f and                    // depth held at the standard footprint
        std::abs(w.w - 0.60f) < 0.10f;
    std::printf("CountableBelief::self_test [wall-flush partial] %s  cy=%.3f h=%.3f w=%.3f back_gap=%.3f λ=%.1f\n",
                ok_wall ? "PASS" : "FAIL", w.cy, w.h, w.w, back_y, bw.last_wall_lambda());

    // ── (b) FREE-STANDING: a far wall must NOT drag the bed ────────────────────────────────────────
    // Same front-only cloud, but the nearest wall is 5 m away. The flush mixture weight → ~0, so accumulate_wall
    // is inert: the bed must stay put (cy≈0.30 from the front face + footprint prior), NOT slide toward the
    // wall to make its back flush at y=−5.
    CountableFrame ff = fw;
    ff.wall.p = {0.0f, -5.0f};                               // wall 5 m behind (out of reach)
    CountableBeliefState sf{0.50f, 0.30f, 1.70f, 0.60f, 0.60f, kPiWall};
    CountableBelief bf(sf, P);
    bf.set_room_interior({0.5f, 5.0f});
    for (int it = 0; it < 60; ++it) bf.update(ff);
    const auto& fr = bf.state();
    const bool ok_free =
        std::abs(fr.cy - 0.30f) < 0.10f and                  // not dragged toward the far wall
        std::abs(fr.h - 0.60f) < 0.12f and
        bf.last_wall_lambda() < 1.0f;                        // flush precision essentially off
    std::printf("CountableBelief::self_test [free-standing]     %s  cy=%.3f h=%.3f λ=%.3f\n",
                ok_free ? "PASS" : "FAIL", fr.cy, fr.h, bf.last_wall_lambda());

    // ── (b′) WALL NO-CROSS: the bed must not penetrate the wall behind it ────────────────────────────
    // Wall along y=0 (interior on +y, inward normal +y). A FRONT-only cloud whose front face sits at y=+0.20 with
    // the standard 0.60 m depth prior places the BACK face at y≈−0.40 — buried 0.40 m INSIDE the wall. That far
    // past, the flush mixture weight exp(−(gap/reach)²) has decayed to ~0, so the two-sided flush factor can no
    // longer pull it out: WITHOUT the one-sided no-cross term the box stays CROSSED (back≈−0.40). WITH it (precision
    // grows with penetration) the back is driven back to the interior side (gap ≥ ~0). As with the short-height
    // prior above, the test engages a FIRM precision to demonstrate the mechanism cleanly; the shipped default
    // (2000) is gentler (it strongly reduces, but does not fully null, a deep forced penetration).
    const CountableBeliefState gtc{0.50f, -0.10f, 1.70f, 0.60f, 0.60f, kPiWall};   // front face at y=+0.20
    CountableFrame fc;
    fc.points = front_only_cloud(gtc);
    fc.R.assign(fc.points.size(), P.sigma_base_m * P.sigma_base_m);
    fc.wall.ok = true; fc.wall.p = {0.0f, 0.0f}; fc.wall.n = {0.0f, 1.0f}; fc.wall.sigma_m = 0.02f;
    const CountableBeliefState sc{0.50f, -0.10f, 1.70f, 0.60f, 0.60f, kPiWall};    // seed already crossing (back at −0.40)

    CountableBeliefParams Poff = P; Poff.wall_no_cross_precision = 0.0f;         // constraint OFF (baseline)
    CountableBelief boff(sc, Poff); boff.set_room_interior({0.5f, 5.0f});
    for (int it = 0; it < 80; ++it) boff.update(fc);
    const float back_off = boff.back_centre(boff.state()).y();                      // expect strongly negative (crossed)

    CountableBeliefParams Pon = P; Pon.wall_no_cross_precision = 100000.0f;      // firm, to demonstrate the null
    CountableBelief bon(sc, Pon); bon.set_room_interior({0.5f, 5.0f});
    for (int it = 0; it < 80; ++it) bon.update(fc);
    const float back_on = bon.back_centre(bon.state()).y();                         // expect ≥ ~0 (does not cross)

    // A bed genuinely IN FRONT of the wall (back at y≈+0.30) must be UNAFFECTED (no-cross residual = 0 there).
    const CountableBeliefState gtf{0.50f, 0.60f, 1.70f, 0.60f, 0.60f, kPiWall};     // front face at y=+0.90, back at +0.30
    CountableFrame fcf; fcf.points = front_only_cloud(gtf);
    fcf.R.assign(fcf.points.size(), P.sigma_base_m * P.sigma_base_m);
    fcf.wall.ok = true; fcf.wall.p = {0.0f, 0.0f}; fcf.wall.n = {0.0f, 1.0f}; fcf.wall.sigma_m = 0.02f;
    CountableBelief bfront(gtf, Pon); bfront.set_room_interior({0.5f, 5.0f});
    for (int it = 0; it < 80; ++it) bfront.update(fcf);
    const float back_front = bfront.back_centre(bfront.state()).y();                // expect ≈ +0.30 (untouched)

    const bool ok_nocross =
        back_off   < -0.15f and      // WITHOUT the constraint: the back penetrates the wall
        back_on    > -0.05f and      // WITH it: the back does not cross (gap ≥ ~0)
        back_front >  0.15f;         // a genuinely-in-front bed is unaffected
    std::printf("CountableBelief::self_test [wall no-cross]      %s  back_off=%.3f back_on=%.3f back_front=%.3f\n",
                ok_nocross ? "PASS" : "FAIL", back_off, back_on, back_front);

    // ── (c) FRONT (door) yaw resolver ──────────────────────────────────────────────────────────────
    // A SQUARE bed (w==h ⇒ all 4 door modes allowed) initially believed with its door facing +X (yaw=0 ⇒
    // door local −Y faces bearing atan2(−cos0,sin0)=atan2(−1,0)=−π/2). Feed a run of confident cues that the
    // door actually faces +Y (bearing +π/2). The resolver must rotate the belief so its door normal ends up
    // pointing at +π/2, and a converged belief must NOT be flipped by one low-confidence contradictory cue.
    constexpr float kHalfPi = 0.5f * static_cast<float>(M_PI);
    const auto wrap2pi = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
    const auto door_bearing = [&](const CountableBelief& b)   // room bearing the believed door (local −Y) faces
    { const float y = b.state().yaw; return std::atan2(-std::cos(y), std::sin(y)); };

    CountableBeliefState sq{0.0f, 0.0f, 1.70f, 0.60f, 0.60f, 0.0f};   // square footprint, door believed at −π/2
    CountableBelief bd(sq, P);
    const float sigma_yaw_undecided = std::sqrt(bd.yaw_marginal_var());   // (c) wide when the accumulator is ~0
    const FrontCue cue_pos_y{ static_cast<float>(kHalfPi), 0.9f };        // door faces +Y, high confidence
    for (int it = 0; it < 30; ++it) bd.resolve_front(cue_pos_y, 1.0f);
    const float dyaw_front = std::abs(wrap2pi(door_bearing(bd) - kHalfPi));
    const float sigma_yaw_settled = std::sqrt(bd.yaw_marginal_var());     // (c) tightens once evidence accrues

    // A single LOW-confidence cue for the OPPOSITE door direction must not flip the now-settled belief.
    const float yaw_before_bad = bd.state().yaw;
    const FrontCue cue_bad{ static_cast<float>(-kHalfPi), 0.05f };
    const bool flipped_on_bad = bd.resolve_front(cue_bad, 0.1f);
    const bool ok_front =
        dyaw_front < 0.05f and                        // door now faces the observed bearing (+Y)
        not flipped_on_bad and                        // a weak contradictory cue does not flip a settled door
        std::abs(wrap2pi(bd.state().yaw - yaw_before_bad)) < 1e-4f and
        sigma_yaw_undecided > 1.0f and                // (c) undecided ⇒ honest wide σ_yaw (>~57°): the discrete
                                                      //     door-mode entropy dominates the reported variance
        sigma_yaw_settled   < 0.7f and                // (c) resolved ⇒ discrete entropy collapses to ≈Σ(5,5) only
        sigma_yaw_settled   < 0.5f * sigma_yaw_undecided;
    std::printf("CountableBelief::self_test [front-resolver]     %s  door_bearing=%.3f (gt %.3f) σyaw %.2f→%.2f p=%.2f\n",
                ok_front ? "PASS" : "FAIL", door_bearing(bd), kHalfPi,
                sigma_yaw_undecided, sigma_yaw_settled, bd.front_confidence());

    // (d)-(f), the shape LLR / its accumulator / the singleton deltas, are gone: the class factor is class_log_evidence
    // + class_factor_step (countable_class_evidence.h), tested by class_evidence_test and class_factor_test.

    // ── (g) SHORT-HEIGHT PRIOR: fitting a 70 cm cloud yields a HIGHER FE than a 1.7 m cloud (same footprint) ─
    // The one-sided height prior pulls H up toward plaus_height_min, so a genuinely-short cloud fits worse (its
    // observed top face becomes interior → misfit). A clean top face resists a WEAK prior, so this test engages
    // the prior firmly (Ph.plaus_height_prior_gain well past the point where it lifts H to the plausible range)
    // to demonstrate the mechanism; the shipped DEFAULT gain is gentler (firming, not overriding) — the primary
    // short-bed rejector is the plausibility height_ok term, which reads the fitted H directly.
    CountableBeliefParams Ph = P;
    Ph.plaus_height_prior_gain = 20000.0f;   // firm enough to lift a short cloud's H to the plausible range
    std::uniform_real_distribution<float> Uh(-0.5f, 0.5f);
    const auto box_cloud = [&](float Hgt) {
        std::vector<Eigen::Vector3f> cl;
        for (int i = 0; i < 1600; ++i)
        {
            const float u = U01(rng), z = U01(rng) * Hgt; const int face = i & 3;
            float lx, ly;
            if (face == 0) { lx =  0.30f; ly = (u - 0.5f) * 0.60f; }
            else if (face == 1) { lx = -0.30f; ly = (u - 0.5f) * 0.60f; }
            else if (face == 2) { ly =  0.30f; lx = (u - 0.5f) * 0.60f; }
            else                { ly = -0.30f; lx = (u - 0.5f) * 0.60f; }
            cl.push_back({lx + noise(rng), ly + noise(rng), z + noise(rng)});
        }
        for (int i = 0; i < 400; ++i) cl.push_back({Uh(rng) * 0.60f, Uh(rng) * 0.60f, Hgt + noise(rng)});  // top
        return cl;
    };
    const auto fit_fe = [&](float Hgt) {
        CountableBeliefState s0{0.0f, 0.0f, Hgt, 0.60f, 0.60f, 0.0f};
        CountableBelief bb(s0, Ph);
        CountableFrame fr; fr.points = box_cloud(Hgt);
        fr.R.assign(fr.points.size(), Ph.sigma_base_m * Ph.sigma_base_m);
        for (int it = 0; it < 30; ++it) bb.update(fr);
        return bb.mean_energy(fr.points, bb.state(), Ph.sigma_base_m * Ph.sigma_base_m);
    };
    const float fe_short = fit_fe(0.70f);   // short: prior resists ⇒ misfit ⇒ higher FE
    const float fe_tall  = fit_fe(1.70f);   // tall: prior inactive ⇒ clean fit ⇒ lower FE
    const bool ok_height = fe_short > fe_tall;
    std::printf("CountableBelief::self_test [short-height prior] %s  FE(0.70m)=%.3f > FE(1.70m)=%.3f\n",
                ok_height ? "PASS" : "FAIL", fe_short, fe_tall);

    // ── (i) WALL EXPLAINING-AWAY: a wall patch must earn ~no evidence for a bed; a real bed must ────
    // The discriminating case from countable_1.png: YOLO puts a "bed" box on a flat piece of WALL. Both
    // clouds are fitted equally well by a box (a wall slab IS a box face), so free energy alone cannot separate
    // them — the separator is the log Bayes factor vs a scene that already contains the wall.
    {
        CountableBeliefParams Pw = P;
        Pw.wall_explain_frac = 0.25f; Pw.wall_explain_sigma_m = 0.05f;
        CountableBelief bw(CountableBeliefState{0.0f, 0.0f, 1.90f, 0.60f, 0.60f, 0.0f}, Pw);
        // Wall along y at x = 0, inward normal +x (room interior at x>0).
        CountableFrame fw;
        fw.wall.ok = true; fw.wall.p = {0.0f, 0.0f}; fw.wall.n = {1.0f, 0.0f}; fw.wall.sigma_m = 0.02f;

        // (1) A WALL PATCH: a flat vertical sheet lying IN the wall plane (x≈0).
        std::vector<Eigen::Vector3f> wall_pts;
        for (int i = 0; i < 600; ++i)
            wall_pts.push_back({noise(rng), U(rng) * 0.4f, U01(rng) * 1.9f});
        // (2) A REAL COUNTABLE standing against that wall: visible FRONT face 0.60 m into the room (x≈0.60).
        std::vector<Eigen::Vector3f> countable_pts;
        for (int i = 0; i < 600; ++i)
            countable_pts.push_back({0.60f + noise(rng), U(rng) * 0.3f, U01(rng) * 1.9f});

        const float Rq = bw.sigma2();
        // Box hypotheses fitted to each cloud (both are legitimate box fits — that is the whole difficulty).
        const CountableBeliefState box_on_wall  {0.0f, 0.0f, 1.90f, 0.60f, 0.60f, 0.0f};   // centre in the wall
        const CountableBeliefState box_on_floor {0.30f, 0.0f, 1.90f, 0.60f, 0.60f, 0.0f};  // front face at x=0.60
        bw.set_frame_wall_for_test(fw.wall);
        const float gain_wall   = bw.box_log_evidence_gain(wall_pts,   box_on_wall,  Rq);
        const float gain_countable = bw.box_log_evidence_gain(countable_pts, box_on_floor, Rq);
        // last_wall_resp() is a side effect of scoring, so score each cloud then read it.
        bw.mean_energy(wall_pts, box_on_wall, Rq);
        const float resp_wall = bw.last_wall_resp();
        bw.mean_energy(countable_pts, box_on_floor, Rq);
        const float resp_countable = bw.last_wall_resp();
        // The wall patch must gain far less than the real bed, and its points must be owned by the wall.
        const bool ok_explain = gain_countable > 1.0f and gain_wall < 0.25f * gain_countable and
                                resp_wall > 0.5f and resp_countable < 0.05f;
        std::printf("CountableBelief::self_test [wall explain-away] %s  gain wall=%+.2f obj=%+.2f | wall-resp %.2f vs %.2f\n",
                    ok_explain ? "PASS" : "FAIL", gain_wall, gain_countable, resp_wall, resp_countable);

    // ── (j) DOOR-MODE LOCK: a saturated incumbent must still be overtakeable ──────────────────────────
    // Replays the live failure (etc/ai2_log.csv): hundreds of frames of one static view drive the incumbent's
    // accumulator to the clamp; then the robot moves and sees the door on a DIFFERENT face. With the old
    // independent per-mode clamp the challenger was bounded by the same ±6 and had to be STRICTLY greater, so
    // 6.0 > 6.0 failed and the mode could never change — front_conf sat at 0.996 (= softmax[+6,0,−6,0]) for
    // thousands of cycles while the cue said "the door is 90° from where you think it is".
    bool ok_lock = false;
    {
        CountableBelief bl(CountableBeliefState{0.0f, 0.0f, 1.90f, 0.60f, 0.60f, 0.0f}, P);
        // Phase 1: 300 identical frames confirming the CURRENT mode (door on local −Y ⇒ bearing = yaw − π/2).
        for (int i = 0; i < 300; ++i)
            bl.resolve_front(FrontCue{bl.state().yaw - kHalfPi, 0.6f}, 1.0f);
        const float conf_locked = bl.front_confidence();
        const float yaw_before  = bl.state().yaw;
        // Phase 2: the robot moves and now sees the door on local +X (bearing = yaw). The belief MUST turn.
        bool flipped = false;
        for (int i = 0; i < 60 and not flipped; ++i)
            flipped = bl.resolve_front(FrontCue{bl.state().yaw, 0.6f}, 1.0f);
        const float turned = std::abs(std::remainder(bl.state().yaw - yaw_before, 2.0f * static_cast<float>(M_PI)));
        ok_lock = conf_locked > 0.9f and flipped and std::abs(turned - kHalfPi) < 0.05f;
        std::printf("CountableBelief::self_test [door-mode lock]    %s  saturated conf=%.3f → %s, turned %.1f°\n",
                    ok_lock ? "PASS" : "FAIL", conf_locked,
                    flipped ? "RECANTED" : "STUCK (locked)", turned * 57.29578f);
    }

    // ── (k) INFERRED VOLATILITY (MODEL_HISTORY.md §3) — the two properties any fix must have ─────────
    // The doc's own acceptance test: a STATIC object must show ω falling and its unobserved σ no longer
    // growing, while a MOVED object must still adapt within seconds. A Σ-clamp passes only the first; an
    // evidence-count stiffener only the second. Making Q itself inferred is what moves both.
    bool ok_vol = false;
    {
        CountableBeliefParams Pv = P;
        Pv.volatility_infer = true;
        Pv.volatility_lr = 0.05f;

        // Drive ω directly with the same update the filter applies, so the test exercises the real code.
        const auto run = [&](float step_m, int frames) {
            CountableBelief b(CountableBeliefState{0.0f, 0.0f, 1.90f, 0.60f, 0.60f, 0.0f}, Pv);
            Eigen::Matrix<float, 6, 1> d = Eigen::Matrix<float, 6, 1>::Zero();
            for (int i = 0; i < frames; ++i) { d(3) = (i % 2 ? step_m : -step_m); b.update_volatility_for_test(d); }
            return b;
        };
        // (1) STATIC: the belief barely moves (0.2 mm jitter on w) for 600 measured frames.
        CountableBelief b_static = run(0.0002f, 600);
        // (2) MOVED: the bed is shoved — 4 cm steps.
        CountableBelief b_moved  = run(0.04f, 600);

        const float w0   = std::log(Pv.process_std_m * Pv.process_std_m);   // ω₀ for a length DOF
        const float ws   = b_static.log_volatility()(3);
        const float wm   = b_moved.log_volatility()(3);
        // Retention: frames to double σ_w², τ = Σ/Q. Report the RATIO against the constant-Q baseline.
        const float tau_ratio_static = std::exp(w0 - ws);
        const float tau_ratio_moved  = std::exp(w0 - wm);
        ok_vol = ws < w0 - 1.0f and wm > w0 + 1.0f and tau_ratio_static > 3.0f and tau_ratio_moved < 0.5f;
        std::printf("CountableBelief::self_test [volatility]        %s  omega0=%.2f | static->%.2f (retention x%.1f) | moved->%.2f (retention x%.2f)\n",
                    ok_vol ? "PASS" : "FAIL", w0, ws, tau_ratio_static, wm, tau_ratio_moved);
    }

        return ok and ok_wall and ok_free and ok_nocross and ok_front and
               ok_height and ok_explain and ok_lock and ok_vol;
    }
}

}  // namespace rc
