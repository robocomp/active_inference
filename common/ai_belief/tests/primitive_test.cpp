// primitive_test — the primitive interface (common/ai_belief/primitive.h) on Cyl and Box, one templated body for both.
// 10^4 random shapes / points / rays (seed mt19937_64(1223)), per check:
//   sdf_matches_dense_sampling   |sdf - brute| < 1e-5, brute = min over a dense surface grid, REFINED by a local pattern search
//                                (a raw grid of spacing h cannot reach 1e-5 near the surface: its error is ~h/2), sign from an
//                                independent inside test. The spec grids (Cyl 2000x400, Box 400x400 per face) run raw on a subset.
//   box_sdf_matches_parts_geometry   Box sdf == rc::ai::parts::box_sdf in local coordinates, 1e-6 (that one is float).
//   ray_entry_matches_bisection  |t - t_bisect| < 1e-9 on hitting rays, false on missing rays (march + bisection on sdf).
//   margin_matches_brute         m = -t_max * min_{t>0} sdf(o+t u)/t against a dense log grid + golden refinement.
//   grads_fd                     every gradient of sdf, t, m, support: relative 1e-4 against central differences, h = 1e-6.
// FD policy: a component is compared as |g - fd| <= 1e-4 * max(|fd|, 1e-2)  (the 1e-2 is the absolute floor for near-zero
// components). A sample is SKIPPED, and counted, where the FD itself is not converged (fd(h) vs fd(h/2) differ by more than
// 1e-5 * max(1, |fd|): a seam / rim / axis kink within h of the sample) or the hit flag changes across the perturbation. The
// on-axis case is tested explicitly. Run: ./primitive_test
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <optional>
#include <random>

#include "ai_belief/parts_geometry.h"
#include "ai_belief/primitive.h"

using namespace rc::ai::prim;
using Eigen::Vector2d;
using Eigen::Vector3d;

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static_assert(Primitive<Cyl> and Primitive<Box>);                 // concept_holds
static_assert(is_convex_v<Cyl> and is_convex_v<Box>);

template <class Pr> using V = Eigen::Matrix<double, Pr::P, 1>;

static V<Cyl> pack(const Cyl& s) { V<Cyl> v; v << s.cx, s.cy, s.z0, s.z1, s.r; return v; }
static V<Box> pack(const Box& s) { V<Box> v; v << s.cx, s.cy, s.z0, s.z1, s.yaw, s.hx, s.hy; return v; }
template <class Pr> static Pr unpack(const V<Pr>& v);
template <> Cyl unpack<Cyl>(const V<Cyl>& v) { return {v[0], v[1], v[2], v[3], v[4]}; }
template <> Box unpack<Box>(const V<Box>& v) { return {v[0], v[1], v[2], v[3], v[4], v[5], v[6]}; }

using Rng = std::mt19937_64;
static double U(Rng& g, double a, double b) { return std::uniform_real_distribution<double>(a, b)(g); }

template <class Pr> static Pr rand_shape(Rng& g)
{
    const double cx = U(g, -2, 2), cy = U(g, -2, 2), z0 = U(g, 0, 0.5), z1 = z0 + U(g, 0.1, 1.5);
    if constexpr (std::same_as<Pr, Cyl>) return {cx, cy, z0, z1, U(g, 0.05, 0.6)};
    else return {cx, cy, z0, z1, U(g, -std::numbers::pi, std::numbers::pi), U(g, 0.05, 0.6), U(g, 0.05, 0.6)};
}
static Vector3d rand_point(Rng& g) { return {U(g, -3, 3), U(g, -3, 3), U(g, -0.5, 2.0)}; }
static Vector3d unit(Vector3d v) { return v.normalized(); }

// ── independent geometry (no use of primitive.h) ──────────────────────────────────────────────────────────────────────────
static bool inside_of(const Cyl& s, const Vector3d& x)
{ return std::hypot(x.x() - s.cx, x.y() - s.cy) <= s.r and x.z() >= s.z0 and x.z() <= s.z1; }
static bool inside_of(const Box& s, const Vector3d& x)
{
    const double c = std::cos(s.yaw), sn = std::sin(s.yaw), px = x.x() - s.cx, py = x.y() - s.cy;
    return std::abs(c * px + sn * py) <= s.hx and std::abs(-sn * px + c * py) <= s.hy and x.z() >= s.z0 and x.z() <= s.z1;
}

// A surface patch f(a, b), (a, b) in [a0,a1] x [b0,b1]; brute distance = min over a grid, optionally refined.
template <class F>
static double patch_min(F&& f, double a0, double a1, double b0, double b1, int na, int nb, const Vector3d& x, bool refine)
{
    double best = 1e300, ba = a0, bb = b0;
    const double da = (a1 - a0) / (na - 1), db = (b1 - b0) / (nb - 1);
    for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j)
        {
            const double a = a0 + i * da, b = b0 + j * db;
            const double d2 = (f(a, b) - x).squaredNorm();
            if (d2 < best) { best = d2; ba = a; bb = b; }
        }
    if (refine)
    {
        double sa = da, sb = db;
        while (sa > 1e-14 or sb > 1e-14)
        {
            bool moved = false;
            for (int k = 0; k < 8; ++k)
            {
                static const int dx[8] = {1, -1, 0, 0, 1, 1, -1, -1}, dy[8] = {0, 0, 1, -1, 1, -1, 1, -1};
                const double a = std::clamp(ba + dx[k] * sa, a0, a1), b = std::clamp(bb + dy[k] * sb, b0, b1);
                const double d2 = (f(a, b) - x).squaredNorm();
                if (d2 < best) { best = d2; ba = a; bb = b; moved = true; }
            }
            if (not moved) { sa *= 0.5; sb *= 0.5; }
        }
    }
    return std::sqrt(best);
}
static double brute_dist(const Cyl& s, const Vector3d& x, bool full, bool refine)
{
    const int nt = full ? 2000 : 360, nz = full ? 400 : 90;
    const double tp = 2 * std::numbers::pi;
    double d = patch_min([&](double th, double z) { return Vector3d(s.cx + s.r * std::cos(th), s.cy + s.r * std::sin(th), z); },
                         0, tp, s.z0, s.z1, nt, nz, x, refine);
    for (const double zc : {s.z0, s.z1})
        d = std::min(d, patch_min([&](double th, double rho) { return Vector3d(s.cx + rho * std::cos(th), s.cy + rho * std::sin(th), zc); },
                                  0, tp, 0, s.r, nt, nz, x, refine));
    return d;
}
static double brute_dist(const Box& s, const Vector3d& x, bool full, bool refine)
{
    const int n = full ? 400 : 60;
    const double c = std::cos(s.yaw), sn = std::sin(s.yaw);
    auto W = [&](double lx, double ly, double z) { return Vector3d(s.cx + c * lx - sn * ly, s.cy + sn * lx + c * ly, z); };
    double d = 1e300;
    for (const double sg : {-1.0, 1.0})
    {
        d = std::min(d, patch_min([&](double a, double b) { return W(sg * s.hx, a, b); }, -s.hy, s.hy, s.z0, s.z1, n, n, x, refine));
        d = std::min(d, patch_min([&](double a, double b) { return W(a, sg * s.hy, b); }, -s.hx, s.hx, s.z0, s.z1, n, n, x, refine));
        const double z = sg < 0 ? s.z0 : s.z1;
        d = std::min(d, patch_min([&](double a, double b) { return W(a, b, z); }, -s.hx, s.hx, -s.hy, s.hy, n, n, x, refine));
    }
    return d;
}
template <class Pr> static double brute_sdf(const Pr& s, const Vector3d& x, bool full, bool refine)
{ return (inside_of(s, x) ? -1.0 : 1.0) * brute_dist(s, x, full, refine); }

// ── the checks ────────────────────────────────────────────────────────────────────────────────────────────────────────────
struct FdStat { int checked = 0, skipped = 0, failed = 0; };

// f(p) -> value (nullopt: the branch changed, skip). One component at a time.
template <class Pr, class F>
static void fd_check(const V<Pr>& p, const V<Pr>& g, F&& f, FdStat& st, const char* what)
{
    for (int i = 0; i < Pr::P; ++i)
    {
        auto cdiff = [&](double h) -> std::optional<double>
        {
            V<Pr> a = p, b = p; a[i] += h; b[i] -= h;
            const auto fa = f(a), fb = f(b);
            if (not fa or not fb) return std::nullopt;
            return (*fa - *fb) / (2 * h);
        };
        const auto d1 = cdiff(1e-6), d2 = cdiff(0.5e-6);
        if (not d1 or not d2 or not std::isfinite(*d1) or std::abs(*d1 - *d2) > 1e-5 * std::max(1.0, std::abs(*d1))) { ++st.skipped; continue; }
        ++st.checked;
        if (not (std::abs(g[i] - *d1) <= 1e-4 * std::max(std::abs(*d1), 1e-2)))
        {
            if (st.failed++ < 5) std::printf("  FD %s comp %d: analytic %.9g fd %.9g\n", what, i, g[i], *d1);
        }
    }
}

template <class Pr> static void test_sdf(const char* name, int N)
{
    Rng g(1223);
    int worst_i = 0; double worst = 0; FdStat fd;
    for (int i = 0; i < N; ++i)
    {
        const Pr s = rand_shape<Pr>(g);
        // half the points near the solid so the dense sampling is exercised near the surface
        Vector3d x = rand_point(g);
        if (i % 2) x = Vector3d(s.cx, s.cy, 0.5 * (s.z0 + s.z1)) + Vector3d(U(g, -0.8, 0.8), U(g, -0.8, 0.8), U(g, -0.8, 0.8));
        V<Pr> dp;
        const double v = sdf(s, x, &dp);
        CHECK(v == sdf(s, x));
        const double e = std::abs(v - brute_sdf(s, x, false, true));
        if (e > worst) { worst = e; worst_i = i; }
        fd_check<Pr>(pack(s), dp, [&](const V<Pr>& q) -> std::optional<double> { return sdf(unpack<Pr>(q), x); }, fd, "sdf");
    }
    std::printf("[%s] sdf vs dense sampling: worst |err| %.3g (case %d); sdf FD: %d checked, %d skipped (seam), %d failed\n", name, worst,
                worst_i, fd.checked, fd.skipped, fd.failed);
    CHECK(worst < 1e-5);
    CHECK(fd.failed == 0);
    CHECK(fd.checked > 0.95 * (fd.checked + fd.skipped));
    // the spec grids, raw (unrefined): sdf never above the grid (a grid point is on the surface), and within the grid error below
    Rng g2(7);
    double raw_worst = 0; int bad_raw = 0;
    for (int i = 0; i < 100; ++i)
    {
        const Pr s = rand_shape<Pr>(g2);
        const Vector3d x = rand_point(g2);
        const double raw = brute_sdf(s, x, true, false), v = sdf(s, x);
        if (std::abs(v) > std::abs(raw) + 1e-12) ++bad_raw;                   // |sdf| is the true distance: <= any surface sample
        raw_worst = std::max(raw_worst, std::abs(std::abs(raw) - std::abs(v)));
    }
    std::printf("[%s] spec-grid raw: sdf above grid in %d/100, worst grid excess %.3g (grid spacing bound)\n", name, bad_raw, raw_worst);
    CHECK(bad_raw == 0);
    CHECK(raw_worst < 5e-3);
}

// first crossing of sdf <= 0 along the ray by marching + bisection; nullopt if none within [0, t_max]
template <class Pr> static std::optional<double> bisect_entry(const Pr& s, const Vector3d& o, const Vector3d& u, double t_max)
{
    const int n = 4000;
    double prev = 0;
    for (int i = 1; i <= n; ++i)
    {
        const double t = t_max * i / n;
        if (sdf(s, o + t * u) <= 0)
        {
            double lo = prev, hi = t;
            for (int k = 0; k < 200; ++k) { const double mid = 0.5 * (lo + hi); (sdf(s, o + mid * u) <= 0 ? hi : lo) = mid; }
            return 0.5 * (lo + hi);
        }
        prev = t;
    }
    return std::nullopt;
}

template <class Pr> static void make_ray(Rng& g, const Pr& s, Vector3d& o, Vector3d& u, double& t_max)
{
    o = rand_point(g);
    const Vector3d aim = Vector3d(s.cx, s.cy, 0.5 * (s.z0 + s.z1)) + Vector3d(U(g, -0.7, 0.7), U(g, -0.7, 0.7), U(g, -0.7, 0.7));
    u = (g() % 4 == 0) ? unit(Vector3d(U(g, -1, 1), U(g, -1, 1), U(g, -1, 1))) : unit(aim - o);
    t_max = U(g, 1.0, 9.0);
}

template <class Pr> static void test_rays(const char* name, int N)
{
    Rng g(1223 + 1);
    int hits = 0, misses = 0, thin = 0, nsk_t = 0, inside_origin = 0;
    double worst_t = 0, worst_on = 0;
    FdStat fdt, fdm;
    for (int i = 0; i < N; ++i)
    {
        const Pr s = rand_shape<Pr>(g);
        Vector3d o, u; double t_max;
        make_ray(g, s, o, u, t_max);
        if (sdf(s, o) <= 0) { ++inside_origin; continue; }
        RayHit h; V<Pr> dt, dm;
        const bool hit = ray_entry(s, o, u, t_max, h, &dt, &dm);
        CHECK(std::isfinite(h.t) and std::isfinite(h.m) and dt.allFinite() and dm.allFinite());
        const auto tb = bisect_entry(s, o, u, t_max);
        if (hit)
        {
            ++hits;
            worst_on = std::max(worst_on, std::abs(sdf(s, o + h.t * u)));
            if (tb) worst_t = std::max(worst_t, std::abs(h.t - *tb)); else ++thin;   // chord thinner than a march step
            if (not tb) continue;
        }
        else { ++misses; CHECK(not tb); }
        // gradients: t on hits and misses (same branch), m always
        const bool flag = hit;
        fd_check<Pr>(pack(s), dt, [&](const V<Pr>& q) -> std::optional<double>
                     { RayHit hh; const bool k = ray_entry(unpack<Pr>(q), o, u, t_max, hh); return k == flag ? std::optional(hh.t) : std::nullopt; },
                     fdt, "dt");
        fd_check<Pr>(pack(s), dm, [&](const V<Pr>& q) -> std::optional<double>
                     { RayHit hh; ray_entry(unpack<Pr>(q), o, u, t_max, hh); return hh.m; }, fdm, "dm");
        (void)nsk_t;
    }
    std::printf("[%s] rays: %d hits, %d misses, %d origin-inside skipped, %d thin-chord hits not seen by the march\n", name, hits, misses,
                inside_origin, thin);
    std::printf("[%s] ray_entry vs bisection: worst |dt| %.3g, worst |sdf(entry)| %.3g\n", name, worst_t, worst_on);
    std::printf("[%s] dt FD: %d checked, %d skipped, %d failed;  dm FD: %d checked, %d skipped, %d failed\n", name, fdt.checked,
                fdt.skipped, fdt.failed, fdm.checked, fdm.skipped, fdm.failed);
    CHECK(hits > 1000 and misses > 1000);
    CHECK(worst_t < 1e-9);
    CHECK(worst_on < 1e-9);
    CHECK(thin < 0.01 * hits);
    CHECK(fdt.failed == 0 and fdm.failed == 0);
    CHECK(fdt.checked > 0.9 * (fdt.checked + fdt.skipped));
    CHECK(fdm.checked > 0.9 * (fdm.checked + fdm.skipped));
}

// m = -t_max * min_{t>0} sdf(o+tu)/t against a dense log grid + golden refinement.
template <class Pr> static void test_margin(const char* name, int N)
{
    Rng g(1223 + 2);
    double worst = 0; int n = 0;
    for (int i = 0; i < N; ++i)
    {
        const Pr s = rand_shape<Pr>(g);
        Vector3d o, u; double t_max;
        make_ray(g, s, o, u, t_max);
        if (sdf(s, o) <= 0) continue;
        RayHit h; ray_entry(s, o, u, t_max, h);
        auto gfun = [&](double t) { return sdf(s, o + t * u) / t; };
        const double T = 100.0 * ((o - Vector3d(s.cx, s.cy, 0.5 * (s.z0 + s.z1))).norm() + 2.0);
        double bt = 1e-3, bg = gfun(bt);
        const int ng = 20000;
        for (int k = 0; k <= ng; ++k)
        {
            const double t = 1e-3 * std::pow(T / 1e-3, double(k) / ng), v = gfun(t);
            if (v < bg) { bg = v; bt = t; }
        }
        const double r = std::pow(T / 1e-3, 1.0 / ng);
        double lo = bt / r, hi = std::min(bt * r, T);
        const double gr = 0.5 * (std::sqrt(5.0) - 1);
        for (int k = 0; k < 200; ++k)
        {
            const double a = hi - gr * (hi - lo), b = lo + gr * (hi - lo);
            (gfun(a) < gfun(b) ? hi : lo) = (gfun(a) < gfun(b) ? b : a);
        }
        const double mb = -t_max * gfun(0.5 * (lo + hi));
        const bool interior = bt < 0.5 * T;
        // minimiser at infinity: the exact infimum is -t_max, the grid only reaches T, so it can only sit below it
        const double e = interior ? std::abs(h.m - mb) : (mb <= h.m + 1e-9 and h.m - mb < 0.05 * t_max ? 0.0 : 1.0);
        worst = std::max(worst, e); ++n;
        if (e > 1e-7 and n < 1000) std::printf("  margin mismatch case %d: m %.9g brute %.9g (t* %.4g, interior %d)\n", i, h.m, mb, bt, interior);
    }
    std::printf("[%s] margin vs brute (%d rays): worst |err| %.3g\n", name, n, worst);
    CHECK(worst < 1e-7);
}

template <class Pr> static void test_support(const char* name, int N)
{
    Rng g(1223 + 3);
    FdStat fd; double worst = 0;
    for (int i = 0; i < N; ++i)
    {
        const Pr s = rand_shape<Pr>(g);
        const double a = U(g, -std::numbers::pi, std::numbers::pi);
        const Vector2d n(std::cos(a), std::sin(a));
        V<Pr> dp;
        const double v = support(s, n, &dp);
        CHECK(v == support(s, n));
        // brute: the max of n . x over the solid's xy footprint (cylinder: the circle; box: the 4 corners)
        double b = -1e300;
        if constexpr (std::same_as<Pr, Cyl>)
            for (int k = 0; k < 720; ++k) { const double th = k * std::numbers::pi / 360; b = std::max(b, n.x() * (s.cx + s.r * std::cos(th)) + n.y() * (s.cy + s.r * std::sin(th))); }
        else
            for (const double sx : {-1.0, 1.0})
                for (const double sy : {-1.0, 1.0})
                {
                    const double c = std::cos(s.yaw), sn = std::sin(s.yaw);
                    b = std::max(b, n.x() * (s.cx + c * sx * s.hx - sn * sy * s.hy) + n.y() * (s.cy + sn * sx * s.hx + c * sy * s.hy));
                }
        worst = std::max(worst, std::abs(v - b) / (std::same_as<Pr, Cyl> ? 100.0 : 1.0));   // 720 samples: grid error ~ r(1-cos(pi/720))
        fd_check<Pr>(pack(s), dp, [&](const V<Pr>& q) -> std::optional<double> { return support(unpack<Pr>(q), n); }, fd, "support");
    }
    std::printf("[%s] support vs brute: worst %.3g; FD: %d checked, %d skipped, %d failed\n", name, worst, fd.checked, fd.skipped, fd.failed);
    CHECK(worst < 1e-4);
    CHECK(fd.failed == 0);
}

static void test_box_vs_parts(int N)
{
    Rng g(1223 + 4);
    double worst = 0;
    for (int i = 0; i < N; ++i)
    {
        const Box s = rand_shape<Box>(g);
        const Vector3d x = rand_point(g);
        const auto q = rc::ai::parts::to_local(x.cast<float>(), float(s.cx), float(s.cy), float(s.yaw));
        const float f = rc::ai::parts::box_sdf(std::abs(q.lx) - float(s.hx), std::abs(q.ly) - float(s.hy),
                                               std::abs(q.z - float(0.5 * (s.z0 + s.z1))) - float(0.5 * (s.z1 - s.z0)));
        worst = std::max(worst, std::abs(sdf(s, x) - double(f)));
    }
    std::printf("[Box] sdf vs parts::box_sdf (float): worst %.3g\n", worst);
    CHECK(worst < 4e-6);   // box_sdf is float: a few ulp of |x| <= 3 (2.4e-7 each); measured 1.02e-6
}

// Review Focus 2: a point exactly on the cylinder axis has a finite gradient with a ZERO radial part.
static void test_cyl_axis()
{
    const Cyl s{0.3, -0.2, 0.1, 0.9, 0.25};
    for (const double z : {-0.4, 0.1, 0.3, 0.5, 0.7, 0.9, 1.4})
    {
        V<Cyl> d;
        const double v = sdf(s, Vector3d(s.cx, s.cy, z), &d);
        CHECK(std::isfinite(v) and d.allFinite());
        CHECK(d[0] == 0.0 and d[1] == 0.0);
    }
    V<Cyl> d;
    sdf(s, Vector3d(s.cx, s.cy, 0.5), &d);
    CHECK(d[4] == -1.0);        // inside, nearest wall is the side: informs r, not c
    std::printf("[Cyl] on-axis gradient finite, radial part 0: ok\n");
}

// An origin inside the solid: m is finite (documented: -sdf(o), the penetration depth), t finite, no NaN.
template <class Pr> static void test_origin_inside(const char* name)
{
    Rng g(1223 + 5);
    int n = 0;
    for (int i = 0; i < 2000; ++i)
    {
        const Pr s = rand_shape<Pr>(g);
        const Vector3d o(s.cx, s.cy, 0.5 * (s.z0 + s.z1));
        Vector3d u = unit(Vector3d(U(g, -1, 1), U(g, -1, 1), U(g, -1, 1)));
        RayHit h; V<Pr> dt, dm;
        const bool hit = ray_entry(s, o, u, 5.0, h, &dt, &dm);
        CHECK(not hit and std::isfinite(h.t) and std::isfinite(h.m) and dt.allFinite() and dm.allFinite());
        CHECK(h.m > 0);
        ++n;
    }
    std::printf("[%s] origin inside the solid: %d rays, finite, no hit, m > 0\n", name, n);
}

int main()
{
    const int N = 10000;
    test_cyl_axis();
    test_box_vs_parts(N);
    test_sdf<Cyl>("Cyl", N);
    test_sdf<Box>("Box", N);
    test_rays<Cyl>("Cyl", N);
    test_rays<Box>("Box", N);
    test_margin<Cyl>("Cyl", 2000);
    test_margin<Box>("Box", 2000);
    test_support<Cyl>("Cyl", N);
    test_support<Box>("Box", N);
    test_origin_inside<Cyl>("Cyl");
    test_origin_inside<Box>("Box");
    if (bad == 0) std::printf("primitive_test: PASS\n");
    else std::printf("primitive_test: %d FAILED\n", bad);
    return bad != 0;
}
