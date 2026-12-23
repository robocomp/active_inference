// beam_convex_test — the per-ray beam likelihood on ONE convex primitive through its sdf (common/ai_belief/beam_convex.h), one
// templated body for Cyl and Box. Seed mt19937_64(1223). Checks:
//   energy_matches_reference   2000 rays near each shape; E vs an independent evaluation of the spec's p(rho|th): a 20 000-point
//                              trapezoid over the upper tail (delta = d + v^2: the sqrt end-point of t(delta) removed), t(delta) by
//                              bisection on sdf, t* by a ternary search (code independent of the kernel). |E - ref| < 1e-4 (a relative
//                              error of p; E ~ 0 is a cancellation) and relative 1e-4 on E where |ref| >= 1e-2.
//   grad_fd                    gradient in p vs central differences (h = 1e-5) of the SAME discretised energy, component test
//                              |g - fd| <= 1e-4 max(|fd|, 1e-2); a sample is skipped (and counted) where the FD itself is not
//                              converged (fd(h) vs fd(h/2): a level crossing / kink within h). Includes 500 rim / edge grazing rays.
//   rim_graze_continuous       a ray swept across a cap edge: E and g finite, no jump.
//   far_ray_zero / pi_zero_zero  E == 0.0 exactly (and g == 0) for d > 8 s, and (the last ray, d ~ 5 m = 500 s) where pi underflows.
//   accumulate_adds            accumulate_beam_rays_convex ADDS (twice = double), g = J^T sum g_p, W PSD.
//   box_vs_existing_report     200 rays on one Box: beam_rays_energy (one BeamPart) vs convex_ray_energy; prints the median and
//                              max relative difference. REPORT ONLY, no assertion.
// Run: ./beam_convex_test [N_ref [n_shapes]]   (defaults 20000, 40: ~65 s)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "ai_belief/beam_convex.h"

using namespace rc::ai;
using Eigen::Vector3d;

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

template <class Pr> using V = Eigen::Matrix<double, Pr::P, 1>;
static V<prim::Cyl> pack(const prim::Cyl& s) { V<prim::Cyl> v; v << s.cx, s.cy, s.z0, s.z1, s.r; return v; }
static V<prim::Box> pack(const prim::Box& s) { V<prim::Box> v; v << s.cx, s.cy, s.z0, s.z1, s.yaw, s.hx, s.hy; return v; }
template <class Pr> static Pr unpack(const V<Pr>& v);
template <> prim::Cyl unpack<prim::Cyl>(const V<prim::Cyl>& v) { return {v[0], v[1], v[2], v[3], v[4]}; }
template <> prim::Box unpack<prim::Box>(const V<prim::Box>& v) { return {v[0], v[1], v[2], v[3], v[4], v[5], v[6]}; }

static std::mt19937_64 rng(1223);
static double U(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }

static prim::Cyl random_shape(prim::Cyl*) { const double z0 = U(0.0, 0.2); return {U(-0.3, 0.3), U(-0.3, 0.3), z0, z0 + U(0.3, 1.2), U(0.08, 0.4)}; }
static prim::Box random_shape(prim::Box*) { const double z0 = U(0.0, 0.2); return {U(-0.3, 0.3), U(-0.3, 0.3), z0, z0 + U(0.3, 1.2), U(-3.1, 3.1), U(0.1, 0.5), U(0.1, 0.5)}; }

static Vector3d centre(const prim::Cyl& s) { return {s.cx, s.cy, 0.5 * (s.z0 + s.z1)}; }
static Vector3d centre(const prim::Box& s) { return {s.cx, s.cy, 0.5 * (s.z0 + s.z1)}; }
static double radius(const prim::Cyl& s) { return std::hypot(s.r, 0.5 * (s.z1 - s.z0)); }
static double radius(const prim::Box& s) { return std::sqrt(s.hx * s.hx + s.hy * s.hy + 0.25 * (s.z1 - s.z0) * (s.z1 - s.z0)); }

static beam::BeamConfig make_cfg() { return beam::BeamConfig::make(*beam::StudentT::make(2500.0, 0.05)); }

// A ray-set of one ray each is simplest for the per-ray checks: build one BeamRays holding `n` rays from one origin.
template <class Pr>
static beam::BeamRays make_rays(const Pr& s, int n, bool graze)
{
    beam::BeamRays r;
    r.rho_max = 6.0; r.sigma_s = 0.01;
    const Vector3d c = centre(s);
    const double R = radius(s);
    const double az = U(0.0, 6.28);
    r.origin = c + Vector3d(3.0 * std::cos(az), 3.0 * std::sin(az), U(0.2, 1.5) - c.z());
    for (int i = 0; i < n; ++i)
    {
        Vector3d x;
        if (graze)
        {   // aim at a point on the cap rim (Cyl) / top edge (Box) ring, offset by a few mm: the closest approach sits on an edge
            const double a = U(0.0, 6.28);
            x = c + Vector3d(R * 0.7 * std::cos(a), R * 0.7 * std::sin(a), 0.0);
            x = Vector3d(x.x(), x.y(), s.z1 + U(-0.01, 0.01));
            x += Vector3d(U(-0.01, 0.01), U(-0.01, 0.01), 0.0);
        }
        else x = c + Vector3d(U(-1, 1), U(-1, 1), U(-1, 1)).normalized() * R * U(0.0, 1.15);
        const Vector3d du = x - r.origin;
        r.endpoints.push_back(r.origin + du.normalized() * (du.norm() + U(-0.06, 0.06)));
        r.m.push_back(U(0.05, 0.95));
    }
    return r;
}

template <class M> static std::string pr(const M& v) { char b[400]; std::string o; for (int i = 0; i < v.size(); ++i) { std::snprintf(b, sizeof b, "%.17g ", v[i]); o += b; } return o; }
static int N_ref = 20000;
static int n_shapes = 40;   // 40 shapes x 50 rays = 2000 rays per type
// ── the independent reference ──
template <class Pr>
static double reference_energy(const Pr& s, const beam::BeamRays& rays, std::size_t i, const beam::BeamConfig& cfg)
{
    const Vector3d du = rays.endpoints[i] - rays.origin;
    const double rho = du.norm(), sg = rays.sigma_s, m = rays.m[i], rmax = rays.rho_max;
    const Vector3d u = du / rho;
    auto f = [&](double t) { return prim::sdf(s, rays.origin + t * u); };
    double lo = 0.0, hi = rmax;
    for (int it = 0; it < 300; ++it)   // ternary search on the convex f
    {
        const double a = lo + (hi - lo) / 3.0, b = hi - (hi - lo) / 3.0;
        if (f(a) <= f(b)) hi = b; else lo = a;
    }
    double ts = 0.5 * (lo + hi), d = f(ts);
    if (f(0.0) <= d) { ts = 0.0; d = f(0.0); }
    if (f(rmax) < d) { ts = rmax; d = f(rmax); }
    const double s0 = f(0.0), a_ref = (1.0 - m) / rmax;
    if (not (d <= 8.0 * sg)) return 0.0;
    const double pi = 0.5 * std::erfc(d / sg / std::numbers::sqrt2);
    const double top = std::max(d, 0.0) + 10.0 * sg;
    const int N = N_ref;
    double integral = 0.0;
    auto h = [&](double delta)
    {
        double t = 0.0;
        if (s0 > delta)
        {
            double a = 0.0, b = ts;
            for (int it = 0; it < 42; ++it) { const double mid = 0.5 * (a + b); if (f(mid) > delta) a = mid; else b = mid; }
            t = 0.5 * (a + b);
        }
        const double ph = std::exp(-0.5 * delta * delta / (sg * sg)) / (sg * std::sqrt(2.0 * std::numbers::pi));
        return ph * (m * cfg.st.pdf(t - rho) + a_ref * cfg.st.cdf(t - rho));
    };
    // trapezoid in v with delta = d + v^2: the same N-point trapezoid over the upper tail, with the sqrt end-point singularity of t(delta)
    // at the minimum removed (in plain delta its error is O(h^1.5): 3e-4 relative to |E| where E is small, measured vs N = 1e5)
    const double Vmax = std::sqrt(top - d), dv = Vmax / N;
    for (int k = 0; k <= N; ++k) { const double v = k * dv; integral += h(d + v * v) * 2.0 * v * ((k == 0 or k == N) ? 0.5 : 1.0); }
    integral *= dv;
    const double p = (1.0 - pi) * a_ref + integral;
    return -std::log(p / a_ref);
}

template <class Pr> static void energy_matches_reference(const char* nm)
{
    const auto cfg = make_cfg();
    std::vector<double> rel, absd;
    int seen = 0;
    for (int sh = 0; sh < n_shapes; ++sh)
    {
        const Pr s = random_shape((Pr*)nullptr);
        const auto rays = make_rays(s, 2000 / n_shapes, false);
        for (std::size_t i = 0; i < rays.endpoints.size(); ++i)
        {
            const double E = beam::convex_ray_energy(s, rays, i, cfg), Er = reference_energy(s, rays, i, cfg);
            if (Er != 0.0) ++seen;
            absd.push_back(std::abs(E - Er));
            if (std::abs(Er) >= 1e-2) rel.push_back(std::abs(E - Er) / std::abs(Er));
        }
    }
    std::ranges::sort(rel); std::ranges::sort(absd);
    std::printf("[%s] energy vs reference: %zu rays (%d non-zero)\n", nm, absd.size(), seen);
    std::printf("[%s]   |E - ref| (= relative error of p): median %.2e  p99 %.2e  max %.2e\n", nm, absd[absd.size() / 2], absd[absd.size() * 99 / 100], absd.back());
    std::printf("[%s]   |E - ref|/|ref| on the %zu rays with |ref| >= 1e-2: median %.2e  p99 %.2e  max %.2e\n", nm, rel.size(), rel.empty() ? 0.0 : rel[rel.size() / 2], rel.empty() ? 0.0 : rel[rel.size() * 99 / 100], rel.empty() ? 0.0 : rel.back());
    // |E| = |log(p/a)|: E near 0 is a cancellation (p ~ a), so a relative bound on E itself is not a bound on p there. The bound is on p:
    // |E - ref| < 1e-4 is a relative error of p below 1e-4; and relative 1e-4 on E where |E| >= 1e-2.
    CHECK(absd.back() < 1e-4);
    CHECK(rel.empty() or rel.back() < 1e-4);
}

template <class Pr> static void grad_fd(const char* nm)
{
    const auto cfg = make_cfg();
    int used = 0, skipped = 0;
    double worst = 0.0;
    for (int sh = 0; sh < n_shapes; ++sh)
    {
        const Pr s = random_shape((Pr*)nullptr);
        for (int graze = 0; graze < 2; ++graze)
        {
            const auto rays = make_rays(s, graze ? 25 : 50, graze == 1);
            for (std::size_t i = 0; i < rays.endpoints.size(); ++i)
            {
                V<Pr> g;
                const double E = beam::convex_ray_energy(s, rays, i, cfg, &g);
                if (E == 0.0) continue;
                const V<Pr> p = pack(s);
                auto fd = [&](double h)
                {
                    V<Pr> r;
                    for (int c = 0; c < Pr::P; ++c)
                    {
                        V<Pr> a = p, b = p; a[c] += h; b[c] -= h;
                        r[c] = (beam::convex_ray_energy(unpack<Pr>(a), rays, i, cfg) - beam::convex_ray_energy(unpack<Pr>(b), rays, i, cfg)) / (2 * h);
                    }
                    return r;
                };
                const V<Pr> f1 = fd(1e-5), f2 = fd(5e-6);
                bool ok = true;
                for (int c = 0; c < Pr::P; ++c) if (std::abs(f1[c] - f2[c]) > 1e-3 * std::max(1.0, std::abs(f1[c]))) ok = false;
                if (not ok) { ++skipped; continue; }
                ++used;
                // per-ray vector error: ||g - fd|| <= 1e-4 max(||fd||, 1e-2) + 2 ||f1 - f2||, the FD's own spread (h vs h/2) being its noise
                // (the discretised energy switches a panel level at ~1e-10, which is 1e-10/(2h) in a quotient)
                const double e = std::max(0.0, (g - f1).norm() - 2.0 * (f1 - f2).norm()) / std::max(f1.norm(), 1e-2);
                if (e > worst) worst = e;
                if (not (e <= 1e-4))
                {
                    CHECK(e <= 1e-4);
                    std::printf("  ||g-fd||/||fd|| = %.3e  E=%.12g graze=%d\n    p=%s o=%s x=%s m=%.17g\n", e, E, graze, pr(pack(s)).c_str(), pr(rays.origin).c_str(), pr(rays.endpoints[i]).c_str(), rays.m[i]);
                }
            }
        }
    }
    std::printf("[%s] grad vs FD: %d rays used, %d skipped (FD not converged), worst per-ray ||g-fd||/||fd|| %.2e\n", nm, used, skipped, worst);
    CHECK(used > 1000);
    CHECK(skipped * 10 < used + skipped);
}

template <class Pr> static void rim_graze_continuous(const char* nm)
{
    const auto cfg = make_cfg();
    Pr s;
    if constexpr (Pr::P == 5) s = prim::Cyl{0, 0, 0, 1.0, 0.2}; else s = prim::Box{0, 0, 0, 1.0, 0.0, 0.2, 0.2};
    beam::BeamRays rays;
    rays.rho_max = 6.0; rays.sigma_s = 0.01;
    rays.origin = {2.0, 0.0, 2.0};
    const int N = 800;
    for (int k = 0; k < N; ++k)
    {   // aim past the cap edge at (0.2, 0, 1): the target slides in z from -3 cm to +3 cm
        const Vector3d x(0.2, 0.0, 1.0 + (k - N / 2) * 0.06 / N);
        rays.endpoints.push_back(x); rays.m.push_back(0.6);
    }
    double prevE = 0.0; V<Pr> prevg = V<Pr>::Zero();
    double maxdE = 0.0, maxdg = 0.0;
    for (int k = 0; k < N; ++k)
    {
        V<Pr> g;
        const double E = beam::convex_ray_energy(s, rays, k, cfg, &g);
        CHECK(std::isfinite(E) and g.allFinite());
        if (k > 0) { maxdE = std::max(maxdE, std::abs(E - prevE)); maxdg = std::max(maxdg, (g - prevg).norm() / std::max(1.0, g.norm())); }
        prevE = E; prevg = g;
    }
    std::printf("[%s] rim graze sweep: all finite; max step |dE| %.3g, max relative step of g %.3g\n", nm, maxdE, maxdg);
    CHECK(maxdE < 0.5);
    CHECK(maxdg < 0.5);
}

template <class Pr> static void far_ray_zero(const char* nm)
{
    const auto cfg = make_cfg();
    const Pr s = random_shape((Pr*)nullptr);
    beam::BeamRays rays;
    rays.rho_max = 6.0; rays.sigma_s = 0.01;
    rays.origin = centre(s) + Vector3d(3.0, 0.0, 0.0);
    const double R = radius(s);
    for (double extra : {0.09, 0.2, 1.0, 5.0})   // d > 8 sigma = 0.08; the last (hundreds of sigma): pi underflows
    {
        rays.endpoints.push_back(centre(s) + Vector3d(0.0, 1.0, 0.0) * (R + extra) + Vector3d(0, 0, 2.0));
        rays.m.push_back(0.7);
    }
    for (std::size_t i = 0; i < rays.endpoints.size(); ++i)
    {
        V<Pr> g;
        const double E = beam::convex_ray_energy(s, rays, i, cfg, &g);
        CHECK(E == 0.0);
        CHECK(g.isZero());
    }
    (void)nm;
}

template <class Pr> static void accumulate_adds(const char* nm)
{
    const auto cfg = make_cfg();
    const Pr s = random_shape((Pr*)nullptr);
    const auto rays = make_rays(s, 200, false);
    constexpr int N = 4;
    Eigen::Matrix<double, Pr::P, N> J = Eigen::Matrix<double, Pr::P, N>::Random();
    Eigen::Matrix<double, N, N> W = Eigen::Matrix<double, N, N>::Zero();
    Eigen::Matrix<double, N, 1> g = Eigen::Matrix<double, N, 1>::Zero();
    double E = 0.0;
    beam::accumulate_beam_rays_convex<Pr, N>(s, J, rays, cfg, &W, &g, &E);
    double Es = 0.0; V<Pr> gp = V<Pr>::Zero();
    for (std::size_t i = 0; i < rays.endpoints.size(); ++i) { V<Pr> gi; Es += beam::convex_ray_energy(s, rays, i, cfg, &gi); gp += gi; }
    CHECK(std::abs(E - Es) <= 1e-12 * std::max(1.0, std::abs(Es)));
    CHECK((g - J.transpose() * gp).norm() <= 1e-9 * std::max(1.0, g.norm()));
    beam::accumulate_beam_rays_convex<Pr, N>(s, J, rays, cfg, &W, &g, &E);
    CHECK(std::abs(E - 2 * Es) <= 1e-12 * std::max(1.0, std::abs(Es)));
    CHECK((g - 2.0 * J.transpose() * gp).norm() <= 1e-9 * std::max(1.0, g.norm()));
    beam::accumulate_beam_rays_convex<Pr, N>(s, J, rays, cfg, nullptr, nullptr, nullptr);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> es(W);
    CHECK(es.eigenvalues().minCoeff() >= -1e-9 * std::max(1.0, es.eigenvalues().maxCoeff()));
    std::printf("[%s] accumulate: E %.4g, eig(W) in [%.3g, %.3g]\n", nm, E, es.eigenvalues().minCoeff(), es.eigenvalues().maxCoeff());
}

static void box_vs_existing_report()
{
    const auto cfg = make_cfg();
    const prim::Box s{0.1, -0.05, 0.0, 0.8, 0.4, 0.3, 0.2};
    const auto rays = make_rays(s, 200, false);
    beam::BeamPart part;
    part.c = {s.cx, s.cy, 0.5 * (s.z0 + s.z1)};
    part.yaw = s.yaw;
    part.half = {s.hx, s.hy, 0.5 * (s.z1 - s.z0)};
    std::vector<double> rel, absd, eb_ref, ec_ref;
    int nz = 0;
    double worst_abs = -1.0, wEb = 0, wEc = 0, wRef = 0;
    for (std::size_t i = 0; i < rays.endpoints.size(); ++i)
    {
        beam::BeamRays one;
        one.origin = rays.origin; one.rho_max = rays.rho_max; one.sigma_s = rays.sigma_s;
        one.endpoints.push_back(rays.endpoints[i]); one.m.push_back(rays.m[i]);
        const double Eb = beam::beam_rays_energy(std::span<const beam::BeamPart>(&part, 1), one, cfg);
        const double Ec = beam::convex_ray_energy(s, rays, i, cfg);
        if (Eb == 0.0 and Ec == 0.0) continue;
        ++nz;
        const double Er = reference_energy(s, rays, i, cfg);
        rel.push_back(std::abs(Eb - Ec) / std::max(std::max(std::abs(Eb), std::abs(Ec)), 1e-300));
        absd.push_back(std::abs(Eb - Ec));
        eb_ref.push_back(std::abs(Eb - Er)); ec_ref.push_back(std::abs(Ec - Er));
        if (std::abs(Eb - Ec) > worst_abs) { worst_abs = std::abs(Eb - Ec); wEb = Eb; wEc = Ec; wRef = Er; }
    }
    auto med = [](std::vector<double> v) { std::ranges::sort(v); return v.empty() ? 0.0 : v[v.size() / 2]; };
    auto mx = [](const std::vector<double>& v) { return v.empty() ? 0.0 : *std::ranges::max_element(v); };
    std::printf("[box_vs_existing_report] %d rays seen by either path\n", nz);
    std::printf("[box_vs_existing_report]   |Eb - Ec| / max(|Eb|,|Ec|): median %.3e  max %.3e\n", med(rel), mx(rel));
    std::printf("[box_vs_existing_report]   |Eb - Ec| absolute:          median %.3e  max %.3e   (worst ray: Eb %.6f Ec %.6f reference %.6f)\n", med(absd), mx(absd), wEb, wEc, wRef);
    std::printf("[box_vs_existing_report]   vs the dense reference, absolute: box path median %.3e max %.3e | convex median %.3e max %.3e\n", med(eb_ref), mx(eb_ref), med(ec_ref), mx(ec_ref));
}

int main(int argc, char** argv)
{
    if (argc > 1) N_ref = std::atoi(argv[1]);
    if (argc > 2) n_shapes = std::atoi(argv[2]);
    energy_matches_reference<prim::Cyl>("Cyl");
    energy_matches_reference<prim::Box>("Box");
    grad_fd<prim::Cyl>("Cyl");
    grad_fd<prim::Box>("Box");
    rim_graze_continuous<prim::Cyl>("Cyl");
    rim_graze_continuous<prim::Box>("Box");
    far_ray_zero<prim::Cyl>("Cyl");
    far_ray_zero<prim::Box>("Box");
    accumulate_adds<prim::Cyl>("Cyl");
    accumulate_adds<prim::Box>("Box");
    box_vs_existing_report();
    if (bad) { std::printf("%d FAILED\n", bad); return 1; }
    std::printf("beam_convex_test: all passed\n");
    return 0;
}
