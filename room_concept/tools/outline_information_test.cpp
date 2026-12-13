// Build (from room_concept/):
//   g++ -std=c++23 -O2 -Isrc -I/usr/include/eigen3 tools/outline_information_test.cpp -o /tmp/oit && /tmp/oit
//
// THE OUTLINE'S PER-EDGE INFORMATION (2026-12-05, docs/notes/2026-12-05-live-wall-sigma.md). Synthetic rooms, surface
// cells drawn on the walls with known noise, scored by the real LayoutRefiner::edge_information:
//   mc_iid    independent noise per cell: the scatter of each wall's least-squares (offset, angle) over many draws must
//             match I^-1 (the information is calibrated, NEES/dof ~ 1).
//   mc_corr   noise correlated ALONG the wall (AR(1), 0.25 m): fewer independent cells than cells. The refiner's fitted
//             ell must shrink the information so the scatter still matches (NEES/dof ~ 1); counting every cell as
//             independent (w = 1) is reported beside it and must be over-confident.
//   unseen    a wall with no cells has zero information and NaN covariance (model term alone downstream).
//   rotation  the projected covariance equals the full-matrix formula I^-1 - G (G'IG)^-1 G', is invariant under a
//             rigid motion of the whole scene, and removes the common angle: the variance of the MEAN angle drops to ~0.
//   edit      an edge whose end points did not move keeps its information; a moved one starts from zero.
#include "layout_refiner.h"

#include <print>
#include <random>

namespace
{
int failures = 0, checks = 0;
void check(bool ok, int line, const char* what)
{
    ++checks;
    if (not ok) { ++failures; std::println("FAIL line {}: {}", line, what); }
}
#define CHECK(x) check((x), __LINE__, #x)
using V = Eigen::Vector2f;
const float cell = 0.05f;

/// Surface cells on every edge of the CCW ring P except `skip`, one per cell along the edge, displaced along the
/// inward normal by noise: iid N(0, sig) (rho = 0) or AR(1) with correlation rho between neighbours (same marginal).
std::vector<V> cells(const std::vector<V>& P, float sig, float rho, std::mt19937& rng, int skip = -1)
{
    std::normal_distribution<float> N(0.f, 1.f);
    std::vector<V> out;
    for (std::size_t k = 0; k < P.size(); ++k)
    {
        if (static_cast<int>(k) == skip) continue;
        const V a = P[k], b = P[(k + 1) % P.size()];
        const float L = (b - a).norm(); const V t = (b - a) / L, n(-t.y(), t.x());
        float e = sig * N(rng);
        for (float u = 0.5f * cell + 0.15f; u < L - 0.15f; u += cell)   // keep clear of the corners (no ownership ties)
        {
            out.push_back(a + u * t + e * n);
            e = rho * e + std::sqrt(1.f - rho * rho) * sig * N(rng);
        }
    }
    return out;
}

/// Least-squares (offset, angle) of edge k of P from the cells it owns: d = off + s phi, d along the inward normal.
Eigen::Vector2f fit_edge(const std::vector<V>& P, std::size_t k, const std::vector<V>& S)
{
    const V a = P[k], b = P[(k + 1) % P.size()];
    const float L = (b - a).norm(); const V t = (b - a) / L, n(-t.y(), t.x());
    Eigen::Matrix2f A = Eigen::Matrix2f::Zero(); Eigen::Vector2f y = Eigen::Vector2f::Zero();
    for (const auto& q : S)
    {
        const float u = t.dot(q - a), d = n.dot(q - a);
        if (u < 0.1f or u > L - 0.1f or std::abs(d) > 0.1f) continue;   // its own cells only (the neighbours start 0.15 m in)
        const float s = u - 0.5f * L;
        Eigen::Vector2f j(1.f, s); A += j * j.transpose(); y += j * d;
    }
    return A.ldlt().solve(y);
}

/// NEES / dof of the per-edge fits over `reps` draws against the information of the FIRST draw's evidence (the
/// information depends on the cell layout and the fitted noise, not on the particular draw).
std::pair<double, double> mc(const std::vector<V>& P, float sig, float rho, int reps, std::uint32_t seed)
{
    std::mt19937 rng(seed);
    rc::refine::LayoutRefiner R;
    double nees_w = 0, nees_1 = 0; int nn = 0;
    for (int r = 0; r < reps; ++r)
    {
        const auto S = cells(P, sig, rho, rng);
        const auto I = R.edge_information(P, S);
        // the same likelihood with every cell counted as independent: w = 1
        const auto In = rc::outline::edge_information(P, S, {}, sig, 1e-3f, 1.f);
        for (std::size_t k = 0; k < P.size(); ++k)
        {
            const Eigen::Vector2f x = fit_edge(P, k, S);
            nees_w += x.dot(I[k] * x) / 2.0; nees_1 += x.dot(In[k] * x) / 2.0; ++nn;
        }
    }
    return {nees_w / nn, nees_1 / nn};
}
}  // namespace

int main()
{
    const std::vector<V> rect{{0, 0}, {6, 0}, {6, 4}, {0, 4}};                         // CCW
    const std::vector<V> ell{{0, 0}, {6, 0}, {6, 2.5}, {3.5, 2.5}, {3.5, 4}, {0, 4}};   // CCW L room

    // ── mc_iid: calibrated ─────────────────────────────────────────────────────────────────────────────────
    for (const auto* P : {&rect, &ell})
    {
        const auto [nw, n1] = mc(*P, 0.02f, 0.f, 400, 7);
        std::println("mc_iid   {} edges: NEES/dof = {:.2f} (refiner w)  {:.2f} (w = 1)", P->size(), nw, n1);
        CHECK(nw > 0.8 and nw < 1.25);
    }
    // ── mc_corr: the fitted ell is the N_eff model ───────────────────────────────────────────────────────────
    {
        const float rho = std::exp(-cell / 0.25f);   // AR(1): correlation length 0.25 m
        const auto [nw, n1] = mc(rect, 0.02f, rho, 400, 11);
        std::println("mc_corr  rho {:.3f}: NEES/dof = {:.2f} (refiner w)  {:.2f} (w = 1, every cell independent)", rho, nw, n1);
        CHECK(n1 > 3.0);                 // counting every cell is badly over-confident
        CHECK(nw < 0.5 * n1);            // the fitted ell removes most of it
        CHECK(nw > 0.5 and nw < 2.0);    // and lands near calibrated
    }
    // ── mc_corr_long: the LIVE walls' ell (0.33-0.86 m, 12-06) is longer than 0.25 m; report calibration there ──
    for (const float L : {0.5f, 0.8f})
    {
        const float rho = std::exp(-cell / L);
        const auto [nw, n1] = mc(rect, 0.02f, rho, 400, 13);
        std::println("mc_corr_long ell {:.2f} m rho {:.3f}: NEES/dof = {:.2f} (refiner w)  {:.2f} (w = 1)", L, rho, nw, n1);
    }
    // ── unseen edge ────────────────────────────────────────────────────────────────────────────────────────
    {
        std::mt19937 rng(3);
        const auto S = cells(rect, 0.02f, 0.f, rng, /*skip=*/2);
        rc::refine::LayoutRefiner R;
        const auto I = R.edge_information(rect, S);
        CHECK(I[2].norm() == 0.f);
        CHECK(I[0](0, 0) > 0.f and I[1](0, 0) > 0.f and I[3](0, 0) > 0.f);
        const auto C = rc::outline::covariance_without_rotation(rect, I);
        CHECK(not C[2].allFinite());
        CHECK(C[0].allFinite() and C[1].allFinite() and C[3].allFinite());
    }
    // ── rotation projection ──────────────────────────────────────────────────────────────────────────────────
    {
        std::mt19937 rng(5);
        const auto S = cells(ell, 0.02f, 0.f, rng);
        rc::refine::LayoutRefiner R;
        const auto I = R.edge_information(ell, S);
        const auto C = rc::outline::covariance_without_rotation(ell, I);
        const std::size_t n = ell.size();
        // full-matrix formula
        Eigen::MatrixXf L = Eigen::MatrixXf::Zero(2 * n, 2 * n), G(2 * n, 1);
        const auto g = rc::outline::rotation_jacobians(ell, rc::outline::area_centroid(ell));
        for (std::size_t k = 0; k < n; ++k) { L.block(2 * k, 2 * k, 2, 2) = I[k]; G.block(2 * k, 0, 2, 1) = g[k]; }
        const Eigen::MatrixXf Cf = Eigen::MatrixXf(L.inverse()) - G * (G.transpose() * L * G).inverse() * G.transpose();
        float worst = 0.f;
        for (std::size_t k = 0; k < n; ++k)
            worst = std::max(worst, (C[k] - Cf.block(2 * k, 2 * k, 2, 2)).norm() / Cf.block(2 * k, 2 * k, 2, 2).norm());
        std::println("rotation full-matrix agreement: worst relative block error {:.2e}", worst);
        CHECK(worst < 1e-3f);
        // the common angle is gone: the information-weighted mean rotation has ~zero variance after projection
        const float var_common = (G.transpose() * L * Cf * L * G)(0, 0) / std::pow((G.transpose() * L * G)(0, 0), 2.f);
        const float var_before = 1.f / (G.transpose() * L * G)(0, 0);
        std::println("rotation common-mode variance: before {:.3e} rad^2, after {:.3e}", var_before, var_common);
        CHECK(var_common < 1e-3f * var_before);
        for (std::size_t k = 0; k < n; ++k) CHECK(C[k](1, 1) < I[k].inverse()(1, 1));
        // invariance under a rigid motion of the whole scene (ring and cells together)
        const float th = 0.7f; const Eigen::Rotation2Df Rt(th); const V tr(3.f, -2.f);
        std::vector<V> ell2, S2;
        for (const auto& v : ell) ell2.push_back(Rt * v + tr);
        for (const auto& q : S) S2.push_back(Rt * q + tr);
        const auto C2 = rc::outline::covariance_without_rotation(ell2, R.edge_information(ell2, S2));
        float wr = 0.f;
        for (std::size_t k = 0; k < n; ++k) wr = std::max(wr, (C2[k] - C[k]).norm() / C[k].norm());
        std::println("rotation rigid-motion invariance: worst relative block change {:.2e}", wr);
        CHECK(wr < 2e-2f);
    }
    // ── edit carry ─────────────────────────────────────────────────────────────────────────────────────────
    {
        std::vector<Eigen::Matrix2f> I(4);
        for (int k = 0; k < 4; ++k) I[k] = (k + 1.f) * Eigen::Matrix2f::Identity();
        const std::vector<V> moved{{0, 0}, {6.3f, 0}, {6.3f, 4}, {0, 4}};   // the east wall slid 0.3 m
        const auto J = rc::outline::carry_through_edit(rect, I, moved);
        CHECK(J[3].isApprox(I[3]));               // the west wall did not move
        CHECK(J[1].norm() == 0.f);                // the slid wall starts again
        CHECK(J[0].norm() == 0.f and J[2].norm() == 0.f);   // its neighbours' end points moved too
        const auto back = rc::outline::unpack(rc::outline::pack(I));
        CHECK(back.size() == 4 and back[2].isApprox(I[2]));
    }
    std::println("{} / {} checks passed", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
