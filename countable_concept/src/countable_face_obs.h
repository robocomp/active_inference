#pragma once
// Step 3b (2026-12-20) — FACE OBSERVATIONS: the camera's measurement of a box-only object as at most four face positions per frame,
// each with a visibility state, instead of thousands of point residuals. Design: docs/superpowers/specs/2026-12-20-step3-visibility-design.md.
//
// For each vertical face direction d_k ∈ {+x, −x, +y, −y} of the box (room frame, at the state's yaw):
//   e_k   the cloud's robust extreme along d_k, relative to the centre: the soft (logistic, temperature τ) upper q-quantile of
//         x_i = (p_i − c)·d_k, plus the quantile's own inward bias q·L_k (L_k the cloud's span on that axis, from both quantiles).
//         Smooth in the state, so the energy has no jumps (step 0's fault was a hard count).
//   m_k   P(the face's position is MEASURED by this frame) = (1 − cut_k) · [1 − (1 − v_k)(1 − v_top)]:
//           v_k   = Φ(α_k / σ_yaw): the face looks toward the camera (α_k its signed angle to the camera ray, σ_yaw the predicted std);
//           v_top = Φ((z_cam − H) / σ_H): the top is seen, so its far edge reaches every face plane;
//           cut_k = the mask touches an image border AND the extreme projects onto it: Φ(−d_px / stride_px) per touched border.
//   E_k   m_k · ½ r_k² + (1 − m_k) · (−log Φ(r_k)),   r_k = (half_k − e_k) / σ_k:
//         a measured face is a Gaussian measurement; a hidden or cut one says only "the box reaches at least here".
//   σ_k²  σ_lat² sin²ψ_k + R̄ cos²ψ_k: lateral pixel noise across the ray, range noise along it (ψ_k between d_k and the ray).
// GN form: the weights m_k (like the point mixture's responsibilities) are held fixed in the Jacobian; the energy reads them at the
// iterate, so G and J agree on the energy that is minimised. ⚠ q = clutter_frac / 4 (the clutter prior's share beyond ONE of four
// sides — stated, not fitted). ⚠ Occlusion by neighbours is not a censoring cause yet (v2).
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <vector>

#include <Eigen/Dense>

namespace rc::face
{

// The noise a caller (the LiDAR) states for the extreme along face k, at the weighted-mean point / the quantile point:
// sig_lat across the ray (m), sig_rng along it (m). Unset in Input ⇒ the camera's own pixel/range model.
struct FaceNoise { double sig_lat = 0.0, sig_rng = 0.0; };

struct Input
{
    const std::vector<Eigen::Vector3f>* points = nullptr;   // the mask's camera points, room frame
    const std::vector<float>* R = nullptr;                   // per-point range variance (m²); empty ⇒ sigma2
    float sigma2 = 0.0004f;                                  // the default per-point variance
    Eigen::Vector3f cam = Eigen::Vector3f::Zero();           // the camera origin, room frame
    float pixel_sigma_over_f = 0.0f;                         // lateral direction noise per metre of range
    float q = 0.025f;                                        // the extreme's quantile (clutter_frac / 4)
    float sigma_yaw = 0.1f, sigma_H = 0.1f;                  // predicted stds (posterior quantities)
    // the image: room → (col, row, depth), nullopt off-image; the delivered size; the mask raster's stride; border contact
    std::function<std::optional<Eigen::Vector3f>(const Eigen::Vector3f&)> project;
    int cols = 0, rows = 0;
    float stride_px = 1.0f, f_px = 0.0f;                     // the mask raster's stride and the focal length (px)
    std::array<bool, 4> touch{false, false, false, false};  // left, right, top, bottom
    bool cut_unknown_all = false;                            // no camera model and the mask touched a border: every end may be cut
    // the RENDERER's answer (countable_visible_part.h, step 3): m_k = P(plane k is measured) asked of the model's own surface,
    // occluders included. Set ⇒ it replaces the cloud-based (1 − cut)·seen below; unset ⇒ that legacy estimate (tests, no camera).
    std::function<std::array<double, 4>(float cx, float cy, float H, float w, float h, float yaw)> measured;
    // Per-point weights (a probability each, e.g. the labeller's P(point on this object)); null ⇒ weight 1 per point (the camera).
    const std::vector<double>* weights = nullptr;
    // The caller's noise model (LiDAR); unset ⇒ today's camera sigma. Called with (k, weighted mean point) for τ_k and
    // (k, quantile point) for σ_k.
    std::function<FaceNoise(int k, const Eigen::Vector3d& at)> noise;
    double sigma_s2 = 0.0;                                   // the model's own shape variance (m²), added to σ_k²
};

struct Diag { std::array<double, 4> e{}, r{}, m{}, sigma{}, cpsi{}; double v_top = 0.0; };

inline double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
inline double log_Phi(double x)
{
    if (x > -30.0) return std::log(std::max(Phi(x), 1e-300));
    return -0.5 * x * x - std::log(-x) - 0.5 * std::log(2.0 * M_PI);   // the asymptote
}
// φ(x)/Φ(x), stable in the lower tail
inline double mills(double x)
{
    if (x > -30.0) { const double P = Phi(x); return P > 0.0 ? std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI) / P : -x; }
    return -x;
}

// The edge beyond a tail quantile e, from κ = q·n / (ρ(e)·σ) (q·n points past e, ρ(e) the density at e, σ the along-axis noise):
//  · SHEET (a face seen head-on: a plane smeared by noise): the tail past e is a Gaussian tail, κ = (1 − Φ(z)) / φ(z) ⇒ plane = e − z·σ;
//  · EDGE (the end of a surface spread along the axis, smeared by noise): κ = (uΦ(u) + φ(u)) / Φ(u) ⇒ edge = e + u·σ.
// Both monotone in their unknown; solved by bisection (a numerical solve, no model constant).
inline double phi(double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * M_PI); }
// (1 − Φ(z)) / φ(z), the upper-tail Mills ratio
inline double mills_upper(double z) { return (1.0 - Phi(z)) / std::max(phi(z), 1e-300); }
inline double Phi_inv(double p)
{
    double lo = -8.0, hi = 8.0;
    for (int i = 0; i < 60; ++i) { const double m = 0.5 * (lo + hi); (Phi(m) < p ? lo : hi) = m; }
    return 0.5 * (lo + hi);
}
inline double sheet_z(double kappa)
{
    double lo = -8.0, hi = 8.0;   // (1 − Φ(z))/φ(z) falls with z
    for (int i = 0; i < 60; ++i) { const double m = 0.5 * (lo + hi); ((1.0 - Phi(m)) / std::max(phi(m), 1e-300) > kappa ? lo : hi) = m; }
    return 0.5 * (lo + hi);
}
inline double edge_kappa(double u) { return (u * Phi(u) + phi(u)) / std::max(Phi(u), 1e-300); }
inline double edge_u(double kappa)
{
    double lo = -8.0, hi = 8.0;   // (uΦ(u) + φ(u))/Φ(u) rises with u
    for (int i = 0; i < 60; ++i) { const double m = 0.5 * (lo + hi); ((m * Phi(m) + phi(m)) / std::max(Phi(m), 1e-300) < kappa ? lo : hi) = m; }
    return 0.5 * (lo + hi);
}

// Border contact from the mask pixels (the delivered image's coordinates): the raster's first / last cell on each side.
inline std::array<bool, 4> border_touch(const std::vector<Eigen::Vector2f>& px, int cols, int rows, float stride)
{
    std::array<bool, 4> t{false, false, false, false};
    for (const auto& p : px)
    {
        if (p.x() < stride) t[0] = true;
        if (p.x() > float(cols) - 1.0f - stride) t[1] = true;
        if (p.y() < stride) t[2] = true;
        if (p.y() > float(rows) - 1.0f - stride) t[3] = true;
    }
    return t;
}

// The soft upper q-quantile of x (logistic temperature tau): e with Σ S((x_i − e)/τ) = q·n. Returns e, ρ(e) = Σ S'(·)/τ (points per
// metre at e) and, through w, the (index, weight) pairs of de/dθ (σ'_i / Σσ'). Only points within ±kWin·τ of e are summed: beyond
// it S is 0 or 1 to double precision (kWin = 40: e^-40 ≈ 4e-18 — a numerical truncation, not a model constant). O(n).
// With weights: Σ weight_i·S((x_i − e)/τ) = q·Σ weight_i, density Σ weight_i·S'/τ; weights null ⇒ weight 1 (today's expressions).
inline double soft_upper_quantile(const std::vector<double>& x, double q, double tau, std::vector<std::pair<std::size_t, double>>* w,
                                  double* density = nullptr, const std::vector<double>* weight = nullptr)
{
    constexpr double kWin = 40.0;
    const std::size_t n = x.size();
    double Wsum = double(n);
    if (weight) { Wsum = 0.0; for (std::size_t i = 0; i < n; ++i) Wsum += (*weight)[i]; }
    const double target = q * Wsum;
    double e;
    if (not weight)
    {   // the hard quantile, O(n)
        std::vector<double> c = x;
        const std::size_t k0 = std::min(n - 1, std::size_t(std::max(0.0, std::floor(target))));
        std::nth_element(c.begin(), c.begin() + long(k0), c.end(), std::greater<double>());
        e = c[k0];
    }
    else
    {   // the weighted hard quantile: the first x (descending) whose cumulative weight passes the target (unit weights ⇒ the one above)
        std::vector<std::size_t> ord(n);
        for (std::size_t i = 0; i < n; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) { return x[a] > x[b]; });
        double cum = 0.0;
        e = x[ord.back()];
        for (const std::size_t i : ord)
        {
            cum += (*weight)[i];
            if (cum > target) { e = x[i]; break; }
        }
    }
    const auto wt = [&](std::size_t i) { return weight ? (*weight)[i] : 1.0; };
    // the window: points within (kWin + 20)·τ of the start (Newton moves e by far less than 20τ from the hard quantile); above it count 1
    std::vector<std::size_t> idx;
    double above = 0.0;
    const double reach = (kWin + 20.0) * tau;
    for (std::size_t i = 0; i < n; ++i)
    {
        if (weight and not ((*weight)[i] > 0.0)) continue;   // a zero-weight point is exactly absent
        if (x[i] > e + reach) above += wt(i);
        else if (x[i] >= e - reach) idx.push_back(i);
    }
    for (int it = 0; it < 30; ++it)   // Newton on a monotone function (the sum falls as e rises)
    {
        double g = above - target, dg = 0.0;
        for (const std::size_t i : idx)
        {
            const double z = (x[i] - e) / tau;
            if (z > kWin) { g += wt(i); continue; }
            if (z < -kWin) continue;
            const double S = 1.0 / (1.0 + std::exp(-z));
            if (weight) { g += (*weight)[i] * S; dg += (*weight)[i] * (S * (1.0 - S) / tau); }
            else { g += S; dg += S * (1.0 - S) / tau; }
        }
        if (not (dg > 0.0)) break;
        const double step = g / dg;
        e += std::clamp(step, -10.0 * tau, 10.0 * tau);   // ⚠ a numerical step bound (Newton safeguard), not a model constant
        if (std::abs(step) < 1e-6 * tau) break;
    }
    double sum = 0.0;
    if (w) w->clear();
    for (const std::size_t i : idx)
    {
        const double z = (x[i] - e) / tau;
        if (std::abs(z) > kWin) continue;
        const double S = 1.0 / (1.0 + std::exp(-z));
        const double v = weight ? (*weight)[i] * (S * (1.0 - S)) : S * (1.0 - S);
        sum += v;
        if (w and v > 0.0) w->emplace_back(i, v);
    }
    if (density) *density = sum / tau;
    if (w and sum > 0.0) for (auto& [i, v] : *w) v /= sum;
    return e;
}

// The four face terms at state (cx, cy, H, w, h, yaw): adds the GN information to Id, −∇E to bd, the energy to *E (if non-null).
template <class Mat6, class Vec6>
inline void accumulate(const Input& in, float cx, float cy, float H, float wdt, float dep, float yaw, Mat6& Id, Vec6& bd, double* E,
                       Diag* diag = nullptr)
{
    if (not in.points) return;
    if (not in.weights and in.points->size() < 4) return;   // the camera's guard; a weighted caller's evidence is Σw
    const auto& P = *in.points;
    const std::size_t n = P.size();
    if (in.weights and in.weights->size() != n) return;
    const auto wgt = [&](std::size_t i) { return in.weights ? (*in.weights)[i] : 1.0; };
    double W = double(n);   // Σ weight: the evidence count (n on the camera path)
    if (in.weights) { W = 0.0; for (std::size_t i = 0; i < n; ++i) W += (*in.weights)[i]; }
    if (not (W > 0.0)) return;   // no evidence, no term
    const Eigen::Vector2d c(cx, cy);
    const double cy_ = std::cos(double(yaw)), sy_ = std::sin(double(yaw));
    const std::array<Eigen::Vector2d, 4> dir{Eigen::Vector2d(cy_, sy_), Eigen::Vector2d(-cy_, -sy_),
                                             Eigen::Vector2d(-sy_, cy_), Eigen::Vector2d(sy_, -cy_)};
    // d(dir)/dyaw
    const std::array<Eigen::Vector2d, 4> ddir{Eigen::Vector2d(-sy_, cy_), Eigen::Vector2d(sy_, -cy_),
                                              Eigen::Vector2d(-cy_, -sy_), Eigen::Vector2d(cy_, sy_)};
    const std::array<double, 4> half{0.5 * wdt, 0.5 * wdt, 0.5 * dep, 0.5 * dep};
    const std::array<int, 4> size_idx{3, 3, 4, 4};

    double Rbar = 0.0, rng = 0.0;
    Eigen::Vector3d pmean = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < n; ++i)
    {
        const double wi = wgt(i);
        if (in.weights and not (wi > 0.0)) continue;
        const double Ri = (in.R and i < in.R->size() and (*in.R)[i] > 0.0f) ? double((*in.R)[i]) : double(in.sigma2);
        const double ri = double((P[i] - in.cam).norm());
        if (in.weights) { Rbar += wi * Ri; rng += wi * ri; pmean += wi * P[i].cast<double>(); }
        else { Rbar += Ri; rng += ri; if (in.noise) pmean += P[i].cast<double>(); }   // weight 1 per point
    }
    Rbar /= W; rng /= W;
    if (in.weights or in.noise) pmean /= W;
    // across the ray: the pixel noise and the mask raster's quantisation (stride²/12), both per metre of range
    const double q_over_f = in.f_px > 0.0f ? double(in.stride_px) / double(in.f_px) : 0.0;
    const double sig_lat = std::max(1e-4, rng * std::sqrt(double(in.pixel_sigma_over_f) * double(in.pixel_sigma_over_f) + q_over_f * q_over_f / 12.0));
    const double tau_cam = sig_lat * std::sqrt(3.0) / M_PI;   // the logistic's scale whose std (πτ/√3) is the lateral noise
    const double v_top = Phi((double(in.cam.z()) - double(H)) / std::max(1e-4, double(in.sigma_H)));
    if (diag) diag->v_top = v_top;

    // which faces look toward the camera: v_j = Φ(α_j / σ_yaw), α_j the signed angle between face j and the ray to its centre. A face
    // PLANE is reached by the visible surface when the face itself, either face perpendicular to it (its edge), or the top is seen.
    std::optional<std::array<double, 4>> rendered;
    if (in.measured) rendered = in.measured(cx, cy, H, wdt, dep, yaw);
    std::array<double, 4> vis{};
    for (int j = 0; j < 4; ++j)
    {
        const Eigen::Vector2d fc = c + dir[std::size_t(j)] * half[std::size_t(j)];
        const Eigen::Vector2d tocam = in.cam.head<2>().cast<double>() - fc;
        const double tn = tocam.norm();
        const double alpha = tn > 0.0 ? std::asin(std::clamp(dir[std::size_t(j)].dot(tocam / tn), -1.0, 1.0)) : 0.0;
        vis[std::size_t(j)] = Phi(alpha / std::max(1e-4, double(in.sigma_yaw)));
    }
    constexpr int perp_a[4] = {2, 2, 0, 0}, perp_b[4] = {3, 3, 1, 1};
    std::array<std::vector<double>, 4> xs;
    for (int k = 0; k < 4; ++k)
    {
        xs[k].resize(n);
        for (std::size_t i = 0; i < n; ++i)
            xs[k][i] = (P[i].head<2>().cast<double>() - c).dot(dir[k]);
    }
    for (int k = 0; k < 4; ++k)
    {
        std::vector<std::pair<std::size_t, double>> wk;
        double rho = 0.0;
        // a caller's noise model sets τ_k from the weighted mean point; the camera's is one τ for the cloud
        const double tau = in.noise ? in.noise(k, pmean).sig_lat * std::sqrt(3.0) / M_PI : tau_cam;
        const double eq = soft_upper_quantile(xs[k], double(in.q), tau, &wk, &rho, in.weights);
        // the points at the quantile: their weighted mean (ray angle, projection) and de/dyaw (implicit function, exact for c)
        Eigen::Vector3d pstar = Eigen::Vector3d::Zero();
        double de_dyaw = 0.0;
        for (const auto& [i, wi] : wk)
        {
            pstar += wi * P[i].cast<double>();
            de_dyaw += wi * (P[i].head<2>().cast<double>() - c).dot(ddir[k]);
        }
        // the noise along d_k at the extreme: lateral (pixel) across the ray, range along it, plus the smoothing τ
        Eigen::Vector2d ray = (pstar.head<2>() - in.cam.head<2>().cast<double>());
        const double rn = ray.norm();
        if (rn > 0.0) ray /= rn;
        const double cpsi = std::abs(ray.dot(dir[k]));
        double sig_a;
        if (in.noise)
        {
            const FaceNoise fn = in.noise(k, pstar);
            sig_a = std::sqrt(fn.sig_lat * fn.sig_lat * (1.0 - cpsi * cpsi) + fn.sig_rng * fn.sig_rng * cpsi * cpsi + fn.sig_lat * fn.sig_lat
                              + in.sigma_s2);   // + the smoothing's, + the model's shape variance
        }
        else
            sig_a = std::sqrt(sig_lat * sig_lat * (1.0 - cpsi * cpsi) + Rbar * cpsi * cpsi + sig_lat * sig_lat + in.sigma_s2);   // + the smoothing's
        // the edge: SHEET where face k is seen head-on (its visibility × the ray along its normal), EDGE (a surface's end) otherwise
        const double qW = double(in.q) * W;   // q·n, n → Σw
        const double kappa = rho > 0.0 ? qW / (rho * sig_a) : 1.0;
        const double head_on = vis[std::size_t(k)] * cpsi * cpsi;
        // SHEET support: the face holds at most all n points, so the tail past e is at least the fraction q of it: 1 − Φ(z) ≥ q ⇒
        // z ≤ Φ⁻¹(1 − q). A density ρ that σ_a cannot produce (κ below that bound's) means the face is sharper than σ_a: z sits at
        // the bound and the sheet's own σ is the one the observed density implies, q·n / (ρ·M(z)) (M the Mills ratio (1 − Φ)/φ).
        // Without it the bisection runs to its ±8 bracket and puts the plane 8σ_a inside a crisp face.
        const double z_max = Phi_inv(1.0 - double(in.q));
        double z_s = sheet_z(kappa), sig_s = sig_a;
        if (z_s > z_max) { z_s = z_max; sig_s = rho > 0.0 ? qW / (rho * mills_upper(z_max)) : sig_a; }
        // EDGE: past the edge a smeared step's tail is the same Gaussian tail, so the same support holds from the other side,
        // u ≥ −Φ⁻¹(1 − q), and at the bound the smear is the one the density implies, q·n / (ρ·κ_edge(u)).
        double u_e = edge_u(kappa), sig_e = sig_a;
        if (u_e < -z_max) { u_e = -z_max; sig_e = rho > 0.0 ? qW / (rho * edge_kappa(-z_max)) : sig_a; }
        const double e = eq + head_on * (-z_s * sig_s) + (1.0 - head_on) * u_e * sig_e;
        // σ_k: the edge estimate's along-axis noise (its q·n tail points average it down; the two-model blend is the stated limit)
        const double sigma = sig_a * std::sqrt(1.0 + 1.0 / std::max(1.0, qW));
        pstar.head<2>() += (e - eq) * dir[k];   // the EDGE itself (projected for the cut test)
        const double seen = 1.0 - (1.0 - vis[std::size_t(k)]) * (1.0 - v_top) * (1.0 - vis[std::size_t(perp_a[k])]) * (1.0 - vis[std::size_t(perp_b[k])]);
        // cut by the image border: P(the edge lies in a touched border's raster cell), the projected edge's pixel uncertainty being σ_k
        // at its range plus the raster's quantisation
        double cut = in.cut_unknown_all ? 1.0 : 0.0;
        if (in.project)
        {
            const auto uv = in.project(pstar.cast<float>());
            if (not uv) cut = 1.0;   // the edge is off the image: certainly cut
            else
            {
                const double d[4] = {double(uv->x()), double(in.cols) - 1.0 - double(uv->x()), double(uv->y()),
                                     double(in.rows) - 1.0 - double(uv->y())};
                const double rng_e = std::max(1e-3, (pstar - in.cam.cast<double>()).norm());
                const double fpx = in.f_px > 0.0f ? double(in.f_px) : 1.0;
                const double s_px = std::sqrt(std::pow(sigma * fpx / rng_e, 2) + double(in.stride_px) * double(in.stride_px) / 12.0);
                double keep = 1.0;
                for (int b = 0; b < 4; ++b)
                    if (in.touch[std::size_t(b)]) keep *= 1.0 - Phi((double(in.stride_px) - d[b]) / std::max(1e-3, s_px));
                cut = std::max(cut, 1.0 - keep);
            }
        }
        const double m = rendered ? (*rendered)[std::size_t(k)] : (1.0 - cut) * seen;
        const double r = (half[k] - e) / sigma;
        // dr/dθ (the corrections and the weights held fixed: the GN convention for mixture-like weights)
        Eigen::Matrix<double, 6, 1> J = Eigen::Matrix<double, 6, 1>::Zero();
        J(0) = dir[k].x() / sigma;            // −de/dcx = +d_k.x
        J(1) = dir[k].y() / sigma;
        J(size_idx[std::size_t(k)]) = 0.5 / sigma;
        J(5) = -de_dyaw / sigma;
        // The MIXTURE likelihood of the two states (not an average of their energies: a 4 % chance of "uncut" must not let a huge
        // residual dominate): L = m·exp(−r²/2) + (1 − m)·Φ(r) — a seen face's Gaussian (scaled to 1 at r = 0) or "the box reaches
        // at least here". E = −log L; GN: each state's curvature weighted by its responsibility γ.
        const double g_gauss = std::exp(-0.5 * r * r), g_cens = Phi(r);
        const double Lk = std::max(1e-300, m * g_gauss + (1.0 - m) * g_cens);
        const double gamma = m * g_gauss / Lk;
        const double lam = mills(r);
        const double Ek = -std::log(Lk);
        const double grad = gamma * r + (1.0 - gamma) * (-lam);                // dE/dr
        const double curv = gamma + (1.0 - gamma) * lam * (r + lam);           // the GN curvature, by responsibility
        const Eigen::Matrix<double, 6, 1> g = grad * J;
        Id += (curv * J * J.transpose()).template cast<typename Mat6::Scalar>();
        bd -= g.template cast<typename Vec6::Scalar>();
        if (E) *E += Ek;
        if (diag) { diag->e[std::size_t(k)] = e; diag->r[std::size_t(k)] = r; diag->m[std::size_t(k)] = m; diag->sigma[std::size_t(k)] = sigma; diag->cpsi[std::size_t(k)] = cpsi; }
    }
}

}  // namespace rc::face
