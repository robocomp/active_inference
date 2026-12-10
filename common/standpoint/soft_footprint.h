/*
 * common/standpoint/soft_footprint.h — an object's footprint CONVOLVED WITH ITS POSE GAUSSIAN (CS1, 2026-12-10). Pure Eigen/std.
 *
 * Given that object k exists, its footprint sits at  polygon + δ,  δ ~ N(0, Σ) (Σ = the xy block of the published rt_covariance,
 * off-diagonal included). The probability a point c lies inside it is the soft occupancy
 *        q(c) = E_δ[ 1(c ∈ polygon + δ) ]  =  (footprint ∗ N(0, Σ))(c),
 * integrated here by Gauss-Hermite quadrature along Σ's principal axes: 7 × 7 rigid shifts of the polygon with product weights.
 *   · Σ → 0 collapses every shift onto the mean, q is the 0/1 indicator: today's hard footprint.
 *   · ∫ q = the footprint's area for every Σ (a shift moves the polygon, it does not change its area): a wide sigma SMEARS, it does
 *     not grow. No cap, no gain k, no threshold. Negative eigenvalues of a rounding-indefinite Σ are projected to 0.
 * Used by the standpoint oracle's rasteriser (a lattice of q, priced −log(1 − p·q) by OX1's kernel) and by the object agents' own
 * pre-oracle standing weight (rc::nbv), so the controller and the agents read ONE soft occupancy.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

namespace rc::standpoint
{

struct GaussHermite
{
    static constexpr int kN = 7;
    std::array<double, kN> x{}, w{};
    // Golub-Welsch: the nodes are the eigenvalues of the Jacobi matrix (off-diagonals √k), the weights the squared first components
    // of its eigenvectors (probabilists' N(0,1) rule, exact for polynomials of degree 2n−1). A quadrature rule; it decides nothing.
    GaussHermite()
    {
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(kN, kN);
        for (int k = 1; k < kN; ++k) J(k, k - 1) = J(k - 1, k) = std::sqrt(static_cast<double>(k));
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(J);
        double sum = 0.0;
        for (int k = 0; k < kN; ++k) { x[k] = es.eigenvalues()(k); w[k] = es.eigenvectors()(0, k) * es.eigenvectors()(0, k); sum += w[k]; }
        for (int k = 0; k < kN; ++k) w[k] /= sum;   // 1 to rounding: normalised so a certain point is exactly 1
    }
};
inline const GaussHermite& gauss_hermite() { static const GaussHermite g; return g; }

// Calls fn(shift δ, weight) for the 49 quadrature shifts of N(0, cov); the weights sum to 1.
template <class Fn>
void for_each_shift(const Eigen::Matrix2f& cov, Fn&& fn)
{
    const auto& gh = gauss_hermite();
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(cov.cast<double>().selfadjointView<Eigen::Lower>());
    const Eigen::Vector2d sd = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    const Eigen::Matrix2d axes = es.eigenvectors();
    for (int a = 0; a < GaussHermite::kN; ++a)
        for (int b = 0; b < GaussHermite::kN; ++b)
            fn(Eigen::Vector2f((axes.col(0) * (sd(0) * gh.x[a]) + axes.col(1) * (sd(1) * gh.x[b])).cast<float>()), gh.w[a] * gh.w[b]);
}

// Is Σ a real uncertainty (finite, not identically zero)? Zero ⇒ the exact hard path, bit-identical to before CS1.
inline bool has_uncertainty(const Eigen::Matrix2f& cov) { return cov.allFinite() and (cov.array() != 0.f).any(); }

// q(point): the probability the point lies inside the oriented box (centre, w × h along R(yaw)) grown by `pad` on every side,
// when the box is displaced by δ ~ N(0, cov). cov = 0 ⇒ the 0/1 indicator. (The object agents' own standing test: pad = the
// robot's radius.)
inline double box_occupancy(const Eigen::Vector2f& point, float cx, float cy, float w, float h, float yaw, float pad,
                            const Eigen::Matrix2f& cov)
{
    const float c = std::cos(-yaw), s = std::sin(-yaw);
    const auto inside = [&](const Eigen::Vector2f& d)
    {
        const float dx = point.x() - cx - d.x(), dy = point.y() - cy - d.y();
        return std::abs(c * dx - s * dy) <= 0.5f * w + pad and std::abs(s * dx + c * dy) <= 0.5f * h + pad;
    };
    if (not has_uncertainty(cov)) return inside(Eigen::Vector2f::Zero()) ? 1.0 : 0.0;
    double q = 0.0;
    for_each_shift(cov, [&](const Eigen::Vector2f& d, double wgt) { if (inside(d)) q += wgt; });
    return std::min(1.0, q);
}

}  // namespace rc::standpoint
