#pragma once
// ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
// THE OUTLINE'S OWN POSTERIOR, PER EDGE (2026-12-05, docs/notes/2026-12-05-live-wall-sigma.md).
//
// Parameters: per EDGE i (vertex i -> i+1 of a CCW ring), (off, phi) about the edge midpoint m, +off along the inward
// normal n, +phi counter-clockwise; the same convention as delimiting_polygon_cov (cortex dsr_attr_name.h).
//
// Information. The layout refiner's surface-cell likelihood (layout_refiner.h) is, for a cell q owned by edge e,
//   (1-eps) N(d; 0, sigma) + eps / R_eff,   d = n·(q - m) the signed distance to the edge's line.
// Moving the line by (dOff, dPhi) changes d by  -(dOff + s dPhi),  s = t·(q - m) the cell's along-edge coordinate.
// The Fisher information of that mixture, weighted exactly as the refiner weights its NLL (the cell's occupancy
// posterior CS and w = cell / ell, ell the residual correlation length along the walls, i.e. the N_eff model), is
//   I_e = (w / sigma^2) sum_q CS_q r_q [1 s; s s^2],    r_q the cell's inlier responsibility.
// No new constants: sigma, eps, ell are the refiner's own fitted nuisances.
//
// Whole-room rotation. The localiser absorbs a rotation of the whole room. A rotation dTheta about c moves edge e by
// g_e dTheta, g_e = (n_e·R90 (m_e - c), 1). The published covariance is the covariance left after the localiser's
// estimate of that rotation is removed:  Cov(x - g thetaHat) = I^-1 - G (G' I G)^-1 G',  per edge block
//   C_e = I_e^-1 - g_e g_e' / S,   S = sum_k g_k' I_k g_k.
// The STORED information (LTSM) is the raw I_e, before this projection: raw information from independent visits adds,
// a projected one does not.
// ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace rc::outline
{

/// Inlier responsibility of a residual d under (1-eps) N(d; 0, sigma) + eps * exp(log_out).
inline float inlier_responsibility(float d, float sigma, float eps, float log_out)
{
    const float a = std::log(1.f - eps) - 0.5f * (d / sigma) * (d / sigma) - std::log(sigma * 2.5066283f);
    const float b = std::log(eps) + log_out;
    return 1.f / (1.f + std::exp(std::clamp(b - a, -50.f, 50.f)));
}

/// I_e of every edge of the CCW ring V (any orientation; frame = the cells' frame), from surface cells S with
/// class posteriors CS (empty = all 1) and the fitted noise (sigma, eps, w). A cell is owned by its nearest edge and
/// counts only when it projects inside that edge (an end cap says nothing about the line). Zero = no evidence.
inline std::vector<Eigen::Matrix2f> edge_information(const std::vector<Eigen::Vector2f>& V,
                                                     const std::vector<Eigen::Vector2f>& S,
                                                     const std::vector<float>& CS,
                                                     float sigma, float eps, float w)
{
    const std::size_t n = V.size();
    std::vector<Eigen::Matrix2f> I(n, Eigen::Matrix2f::Zero());
    if (n < 3 or not (sigma > 0.f) or not (eps > 0.f and eps < 1.f)) return I;
    float area2 = 0.f, per = 0.f;
    for (std::size_t k = 0; k < n; ++k)
    {
        const auto& a = V[k]; const auto& b = V[(k + 1) % n];
        area2 += a.x() * b.y() - b.x() * a.y(); per += (b - a).norm();
    }
    if (not (std::abs(area2) > 0.f) or not (per > 0.f)) return I;
    const float log_out = -std::log(0.5f * std::abs(area2) / per);   // 1 / R_eff, R_eff = A / P (layout_refiner.h)
    for (std::size_t q = 0; q < S.size(); ++q)
    {
        float best = std::numeric_limits<float>::infinity(), d_line = 0.f, s_mid = 0.f; int owner = -1; bool along = false;
        for (std::size_t k = 0; k < n; ++k)
        {
            const Eigen::Vector2f a = V[k], b = V[(k + 1) % n];
            const float L = (b - a).norm();
            if (not (L > 0.f)) continue;
            const Eigen::Vector2f t = (b - a) / L, nin(-t.y(), t.x());   // inward normal of a CCW ring
            const float u = t.dot(S[q] - a), dp = nin.dot(S[q] - a);
            const float da = std::max({-u, u - L, 0.f});
            const float d = std::hypot(da, dp);
            if (d < best) { best = d; owner = static_cast<int>(k); along = (da == 0.f); d_line = dp; s_mid = u - 0.5f * L; }
        }
        if (owner < 0 or not along) continue;
        const float cs = q < CS.size() ? CS[q] : 1.f;
        const float W = w * cs * inlier_responsibility(d_line, sigma, eps, log_out) / (sigma * sigma);
        Eigen::Matrix2f J; J << 1.f, s_mid, s_mid, s_mid * s_mid;
        I[static_cast<std::size_t>(owner)] += W * J;
    }
    return I;
}

/// The rotation Jacobian g_e of every edge: a whole-room rotation dTheta about c moves (off_e, phi_e) by g_e dTheta.
inline std::vector<Eigen::Vector2f> rotation_jacobians(const std::vector<Eigen::Vector2f>& V, const Eigen::Vector2f& c)
{
    const std::size_t n = V.size();
    std::vector<Eigen::Vector2f> g(n, Eigen::Vector2f::Zero());
    for (std::size_t k = 0; k < n; ++k)
    {
        const Eigen::Vector2f a = V[k], b = V[(k + 1) % n];
        const float L = (b - a).norm();
        if (not (L > 0.f)) continue;
        const Eigen::Vector2f t = (b - a) / L, nin(-t.y(), t.x()), r = 0.5f * (a + b) - c;
        g[k] = Eigen::Vector2f(nin.dot(Eigen::Vector2f(-r.y(), r.x())), 1.f);
    }
    return g;
}

/// The area centroid of a ring (the rotation centre used below).
inline Eigen::Vector2f area_centroid(const std::vector<Eigen::Vector2f>& V)
{
    double A = 0, cx = 0, cy = 0;
    for (std::size_t k = 0; k < V.size(); ++k)
    {
        const auto& a = V[k]; const auto& b = V[(k + 1) % V.size()];
        const double cr = double(a.x()) * b.y() - double(b.x()) * a.y();
        A += cr; cx += (a.x() + b.x()) * cr; cy += (a.y() + b.y()) * cr;
    }
    if (std::abs(A) < 1e-12) { Eigen::Vector2f m = Eigen::Vector2f::Zero(); for (const auto& v : V) m += v; return V.empty() ? m : m / float(V.size()); }
    return Eigen::Vector2f(float(cx / (3 * A)), float(cy / (3 * A)));
}

/// Per-edge statistical covariance of (off, phi) with the whole-room rotation about the area centroid projected out
/// (header). An edge whose information is not invertible has none: NaN (the caller publishes its model term alone).
inline std::vector<Eigen::Matrix2f> covariance_without_rotation(const std::vector<Eigen::Vector2f>& V,
                                                                const std::vector<Eigen::Matrix2f>& I)
{
    const std::size_t n = V.size();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<Eigen::Matrix2f> C(n, Eigen::Matrix2f::Constant(nan));
    if (I.size() != n or n < 3) return C;
    const auto g = rotation_jacobians(V, area_centroid(V));
    double S = 0.0;
    for (std::size_t k = 0; k < n; ++k) if (I[k].allFinite()) S += double(g[k].dot(I[k] * g[k]));
    for (std::size_t k = 0; k < n; ++k)
    {
        if (not I[k].allFinite() or not (I[k].determinant() > 1e-12f * std::max(1.f, I[k].trace() * I[k].trace()))) continue;
        Eigen::Matrix2f Ck = I[k].inverse();
        if (S > 0.0) Ck -= (g[k] * g[k].transpose()) / static_cast<float>(S);
        Ck = 0.5f * (Ck + Ck.transpose());
        if (Ck.allFinite()) C[k] = Ck;
    }
    return C;
}

/// Pack / unpack the per-edge information as (I_oo, I_ophi, I_phiphi) triplets (delimiting_polygon_info).
inline std::vector<float> pack(const std::vector<Eigen::Matrix2f>& I)
{
    std::vector<float> out; out.reserve(3 * I.size());
    for (const auto& m : I) { out.push_back(m(0, 0)); out.push_back(0.5f * (m(0, 1) + m(1, 0))); out.push_back(m(1, 1)); }
    return out;
}
inline std::vector<Eigen::Matrix2f> unpack(const std::vector<float>& f)
{
    std::vector<Eigen::Matrix2f> out; out.reserve(f.size() / 3);
    for (std::size_t i = 0; i + 2 < f.size(); i += 3) { Eigen::Matrix2f m; m << f[i], f[i + 1], f[i + 1], f[i + 2]; out.push_back(m); }
    return out;
}

/// The stored information follows the ring through an edit: an edge whose two end points did not move (tol) keeps
/// its information; an edge an edit created or moved starts from zero (the evidence rejected where it was).
inline std::vector<Eigen::Matrix2f> carry_through_edit(const std::vector<Eigen::Vector2f>& old_ring,
                                                       const std::vector<Eigen::Matrix2f>& I_old,
                                                       const std::vector<Eigen::Vector2f>& new_ring, float tol = 1e-3f)
{
    const std::size_t n = new_ring.size(), m = old_ring.size();
    std::vector<Eigen::Matrix2f> out(n, Eigen::Matrix2f::Zero());
    if (I_old.size() != m) return out;
    for (std::size_t k = 0; k < n; ++k)
        for (std::size_t j = 0; j < m; ++j)
            if ((new_ring[k] - old_ring[j]).norm() < tol and (new_ring[(k + 1) % n] - old_ring[(j + 1) % m]).norm() < tol)
            { out[k] = I_old[j]; break; }
    return out;
}

}  // namespace rc::outline
