// beam_bias_test — where does the minimum of the LiDAR beam likelihood sit on NOISE-FREE rays? (spec 2026-12-24 beam-kernel-bias, step 1)
// It asserts nothing about bias: each case measures and writes one TSV row (two for D2).
//   Usage: beam_bias_test <D1|D2|D3|D4> <bottle|floor|box> <1.2|2.4|4.0> <sigma_s> <out.tsv>      |      beam_bias_test selftest
//   D1  convex kernel d* vs the independent reference d* (sigma_s as given; the 12/24-node kernels are the two binaries)
//   D2a normaliser: Z(d) = integral of the kernel's p(rho|theta) over [0, rho_max] (+ point masses: none, see z_ray), summed over rays,
//       at d = -0.01, 0, +0.01, and dSumZ/dd by central difference
//   D2b only if |dSumZ/dd| <= 1e-6 per ray: 2000 ray sets drawn from p/Z at d = 0, mean and standard error of dE/dd at d = 0
//   D3  kernel d* (one row per sigma_s of the sweep; one process per sigma_s)
//   D4  box only, through beam_rays_energy (the production box kernel): d*, and at sigma_s = 0.010 the reference d*
// The valley is d -> (cy + d, r + d) (Cyl) or (cy + d, hy + d) (Box): the front surface cy - r (cy - hy) stays fixed, the LiDAR looks along +y.
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <locale>
#include <numbers>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "ai_belief/beam_convex.h"
#include "beam_reference.h"

using namespace rc::ai;
using Eigen::Vector3d;

static constexpr double kRhoMax = 6.0, kMember = 0.95;

static beam::BeamConfig make_cfg() { return beam::BeamConfig::make(*beam::StudentT::make(2500.0, 0.05)); }

// locale-independent (std::to_chars): the TSV never acquires a comma separator
static std::string num(double v, int prec = 9) { char b[64]; const auto r = std::to_chars(b, b + sizeof b, v, std::chars_format::general, prec); return std::string(b, r.ptr); }

// ── bodies ──
static prim::Cyl make_true(const prim::Cyl*, const std::string& name, double range)
{
    const double r = name == "bottle" ? 0.03 : 0.25, z0 = name == "bottle" ? 0.75 : 0.0, z1 = name == "bottle" ? 1.00 : 0.8;
    return {0.0, range + r, z0, z1, r};            // the LiDAR origin is (0, 0, zc): front surface cy - r = range
}
static prim::Box make_true(const prim::Box*, const std::string&, double range)
{
    return {0.0, range + 0.25, 0.0, 0.7, 0.0, 0.4, 0.25};
}
static prim::Cyl shifted(const prim::Cyl& s, double d) { return {s.cx, s.cy + d, s.z0, s.z1, s.r + d}; }
static prim::Box shifted(const prim::Box& s, double d) { return {s.cx, s.cy + d, s.z0, s.z1, s.yaw, s.hx, s.hy + d}; }
static double half_w(const prim::Cyl& s) { return s.r; }
static double half_w(const prim::Box& s) { return s.hx; }
static double centre_y(const prim::Cyl& s) { return s.cy; }
static double centre_y(const prim::Box& s) { return s.cy; }

struct Fan { beam::BeamRays rays; int n_miss = 0; };

// 5 rows x columns at 0.25 deg azimuth steps; each ray aimed at (x, cy, z) of the body's centre plane. A miss keeps its ray at rho_max.
template <class Pr> static Fan make_fan(const Pr& s, double sigma_s)
{
    Fan f;
    auto& r = f.rays;
    r.rho_max = kRhoMax; r.sigma_s = sigma_s;
    const double zc = 0.5 * (s.z0 + s.z1);
    r.origin = Vector3d(0.0, 0.0, zc);
    const double dist = centre_y(s) - r.origin.y();
    const double az_max = std::atan(1.5 * half_w(s) / dist), step = 0.25 * std::numbers::pi / 180.0;
    const int K = static_cast<int>(std::floor(az_max / step));
    for (int row = 0; row < 5; ++row)
    {
        const double z = s.z0 + (0.1 + 0.2 * row) * (s.z1 - s.z0);
        for (int k = -K; k <= K; ++k)
        {
            const Vector3d tgt(dist * std::tan(k * step), centre_y(s), z);
            const Vector3d u = (tgt - r.origin).normalized();
            prim::RayHit h;
            const bool hit = prim::ray_entry(s, r.origin, u, kRhoMax, h);
            if (not hit) ++f.n_miss;
            r.endpoints.push_back(r.origin + (hit ? h.t : kRhoMax) * u);
            r.m.push_back(kMember);
        }
    }
    return f;
}

// ── energies ──
template <class Pr> static double kernel_E(const Pr& s, const beam::BeamRays& rays, const beam::BeamConfig& cfg)
{
    Eigen::Matrix<double, Pr::P, 1> J = Eigen::Matrix<double, Pr::P, 1>::Zero();   // energy-only call: J, W, g unused
    double E = 0.0;
    beam::accumulate_beam_rays_convex<Pr, 1>(s, J, rays, cfg, nullptr, nullptr, &E);
    return E;
}
static double box_E(const prim::Box& s, const beam::BeamRays& rays, const beam::BeamConfig& cfg)
{
    beam::BeamPart p;
    p.c = Vector3d(s.cx, s.cy, 0.5 * (s.z0 + s.z1));
    p.half = Vector3d(s.hx, s.hy, 0.5 * (s.z1 - s.z0));
    p.yaw = s.yaw;
    const beam::BeamPart parts[1] = {p};
    return beam::beam_rays_energy(std::span<const beam::BeamPart>(parts, 1), rays, cfg);
}
template <class Pr> static double ref_E(const Pr& s, const beam::BeamRays& rays, const beam::BeamConfig& cfg, bool& conv)
{
    double E = 0.0;
    for (std::size_t i = 0; i < rays.endpoints.size(); ++i)
    {
        bool c = true;
        E += reference_energy_converged(s, rays, i, cfg, &c);
        conv = conv and c;
    }
    return E;
}

// ── the valley minimum ──
template <class F> static double golden(F&& f, double a, double b, double tol = 1e-5)
{
    const double g = (std::sqrt(5.0) - 1.0) / 2.0;
    double c = b - g * (b - a), d = a + g * (b - a), fc = f(c), fd = f(d);
    while (b - a > tol)
    {
        if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c); }
        else         { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d); }
    }
    return 0.5 * (a + b);
}
// coarse scan d in [-0.03, 0.03] at 1 mm (61 values), then golden section on [d_k - 1 mm, d_k + 1 mm] (clipped to the scan range)
template <class F> static double dstar_scan(F&& f, std::string& scan)
{
    int kmin = 0; double best = 1e300;
    for (int i = 0; i <= 60; ++i)
    {
        const double E = f(-0.03 + 0.001 * i);
        if (E < best) { best = E; kmin = i; }
        if (i) scan += ',';
        scan += num(E);
    }
    const double dk = -0.03 + 0.001 * kmin;
    return golden(f, std::max(-0.03, dk - 0.001), std::min(0.03, dk + 0.001));
}
// the reference minimum is searched around the kernel's (each evaluation is a converged quadrature); widened if it lands on the bracket edge
template <class F> static double dstar_around(F&& f, double centre)
{
    for (double w : {0.004, 0.015, 0.03})
    {
        const double d = golden(f, centre - w, centre + w);
        if (std::abs(d - (centre - w)) > 3e-5 and std::abs(d - (centre + w)) > 3e-5) return d;
        std::fprintf(stderr, "reference d* on the bracket edge (w = %g): widening\n", w);
    }
    return std::nan("");
}

// ── D2: the kernel's p(rho | theta), header formula of beam_ray.h ──
//   p = (1-pi)(1-m)p_pass + pi E_{delta|delta>d}[ m St(t(delta)-rho) + (1-m) p_pass G(t(delta)-rho) ],  p_pass = 1/rho_max,  t(delta) = 0 for delta >= s(0)
// p is a density in rho on [0, rho_max] with NO point mass (t = 0 is an atom of t, not of rho; the ray's rho is clamped to rho_max by staging but
// the formula carries no atom there). Integrating over rho first (the order of the two integrals is free):
//   Z = (1-pi)(1-m) + int_{delta>d} phi(delta) [ m A(t(delta)) + (1-m) p_pass B(t(delta)) ] d delta
//   A(t) = int_0^{rho_max} St(t-rho) d rho = G(t) - G(t - rho_max)
//   B(t) = int_0^{rho_max} G(t-rho)  d rho = H(t) - H(t - rho_max),  H(e) = int G = e G(e) + (c^2 + e^2) St(e)/(nu - 1)   (Student-t, nu = 5.25)
// A and B are checked against a converged Simpson quadrature in rho in the selftest; the delta integral is the reference's v^2-trapezoid
// with the same N doubling.
static double Hint(const beam::StudentT& st, double e) { return e * st.cdf(e) + (st.c * st.c + e * e) * st.pdf(e) / (st.nu - 1.0); }
static double A_of(const beam::StudentT& st, double t) { return st.cdf(t) - st.cdf(t - kRhoMax); }
static double B_of(const beam::StudentT& st, double t) { return Hint(st, t) - Hint(st, t - kRhoMax); }

template <class Pr> struct RayGeom
{
    const Pr* s; Vector3d o, u; double rmax, sg, m;
    double ts = 0, d = 0, s0 = 0;
    RayGeom(const Pr& body, const beam::BeamRays& rays, std::size_t i) : s(&body), o(rays.origin), rmax(rays.rho_max), sg(rays.sigma_s), m(rays.m[i])
    {
        const Vector3d du = rays.endpoints[i] - rays.origin;
        u = du / du.norm();
        double lo = 0.0, hi = rmax;
        for (int it = 0; it < 300; ++it) { const double a = lo + (hi - lo) / 3.0, b = hi - (hi - lo) / 3.0; if (f(a) <= f(b)) hi = b; else lo = a; }
        ts = 0.5 * (lo + hi); d = f(ts);
        if (f(0.0) <= d) { ts = 0.0; d = f(0.0); }
        if (f(rmax) < d) { ts = rmax; d = f(rmax); }
        s0 = f(0.0);
    }
    double f(double t) const { return prim::sdf(*s, o + t * u); }
    double t_of(double delta) const
    {
        if (not (s0 > delta)) return 0.0;
        double a = 0.0, b = ts;
        for (int it = 0; it < 60; ++it) { const double mid = 0.5 * (a + b); if (f(mid) > delta) a = mid; else b = mid; }
        return 0.5 * (a + b);
    }
    double pi() const { return 0.5 * std::erfc(d / sg / std::numbers::sqrt2); }
    bool far() const { return not (d <= 8.0 * sg); }
};

template <class Pr> static double z_ray_N(const RayGeom<Pr>& g, const beam::BeamConfig& cfg, int N)
{
    const double a_ref = (1.0 - g.m) / g.rmax;
    const double top = std::max(g.d, 0.0) + 10.0 * g.sg;
    const double Vmax = std::sqrt(top - g.d), dv = Vmax / N;
    double integral = 0.0;
    for (int k = 0; k <= N; ++k)
    {
        const double v = k * dv, delta = g.d + v * v;
        const double t = g.t_of(delta);
        const double ph = std::exp(-0.5 * delta * delta / (g.sg * g.sg)) / (g.sg * std::sqrt(2.0 * std::numbers::pi));
        integral += ph * (g.m * A_of(cfg.st, t) + a_ref * B_of(cfg.st, t)) * 2.0 * v * ((k == 0 or k == N) ? 0.5 : 1.0);
    }
    return (1.0 - g.pi()) * (1.0 - g.m) + integral * dv;
}
template <class Pr> static double z_ray(const Pr& s, const beam::BeamRays& rays, std::size_t i, const beam::BeamConfig& cfg, bool& conv)
{
    const RayGeom<Pr> g(s, rays, i);
    if (g.far()) return 1.0 - g.m;   // the kernel's 8 sigma floor: p = (1-m) p_pass exactly
    int N = 20000;
    double Z = z_ray_N(g, cfg, N);
    for (;;)
    {
        const double Z2 = z_ray_N(g, cfg, 2 * N);
        if (std::abs(Z - Z2) <= 1e-10) return Z2;
        N *= 2; Z = Z2;
        if (N >= 1280000) { conv = false; return Z; }
    }
}
template <class Pr> static double sum_z(const Pr& s, const beam::BeamRays& rays, const beam::BeamConfig& cfg, bool& conv)
{
    double Z = 0.0;
    for (std::size_t i = 0; i < rays.endpoints.size(); ++i) Z += z_ray(s, rays, i, cfg, conv);
    return Z;
}

// one ray's return rho drawn from p/Z of the body s (D2b)
template <class Pr> static double sample_rho(const RayGeom<Pr>& g, const beam::StudentT& st, double Z, std::mt19937_64& rng)
{
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const double pass = (1.0 - g.pi()) * (1.0 - g.m) / Z;
    if (g.far() or U(rng) < pass) return g.rmax * U(rng);
    const double pi = g.pi();
    for (;;)
    {
        const double delta = -g.sg * beam::Phi_inv(pi * U(rng));   // delta ~ N(0, sg) | delta > d  (upper tail by symmetry)
        const double t = g.t_of(delta);
        const double wm = g.m * A_of(st, t), wf = (1.0 - g.m) * B_of(st, t) / g.rmax;
        if (U(rng) >= wm + wf) continue;
        if (U(rng) * (wm + wf) < wm)
        {   // member: e = t - rho ~ St truncated to [t - rho_max, t]
            const double lo = st.cdf(t - g.rmax), hi = st.cdf(t), q = lo + U(rng) * (hi - lo);
            double a = t - g.rmax, b = t;
            for (int it = 0; it < 200; ++it) { const double mid = 0.5 * (a + b); if (st.cdf(mid) < q) a = mid; else b = mid; }
            return std::clamp(t - 0.5 * (a + b), 0.0, g.rmax);
        }
        for (;;)   // foreign: density ~ G(t - rho) on [0, rho_max]
        {
            const double rho = g.rmax * U(rng);
            if (U(rng) < st.cdf(t - rho)) return rho;
        }
    }
}

// ── output ──
struct Row
{
    std::string check, body, range, sigma, nodes = "NA", n_rays = "NA", n_miss = "NA", dk = "NA", dr = "NA", conv = "NA", sumZ = "NA", dZ = "NA",
                sm = "NA", se = "NA", scan = "NA";
};
static void write_tsv(const std::string& path, const std::vector<Row>& rows)
{
    std::ofstream f(path);
    f.imbue(std::locale::classic());
    f << "check\tbody\trange_m\tsigma_s\tnodes\tn_rays\tn_miss\td_star_kernel_m\td_star_ref_m\tref_converged\tsumZ\tdsumZ_dd\tscore_mean\tscore_se\tcoarse_scan\n";
    for (const auto& r : rows)
        f << r.check << '\t' << r.body << '\t' << r.range << '\t' << r.sigma << '\t' << r.nodes << '\t' << r.n_rays << '\t' << r.n_miss << '\t'
          << r.dk << '\t' << r.dr << '\t' << r.conv << '\t' << r.sumZ << '\t' << r.dZ << '\t' << r.sm << '\t' << r.se << '\t' << r.scan << '\n';
}
static bool parse_d(const char* s, double& v) { const std::string t(s); const auto r = std::from_chars(t.data(), t.data() + t.size(), v); return r.ec == std::errc() and r.ptr == t.data() + t.size(); }

template <class Pr> static int run_case(const std::string& check, const std::string& body, double range, double sigma_s, const std::string& out)
{
    if (check == "D4" and not std::is_same_v<Pr, prim::Box>) { std::fprintf(stderr, "D4 is box only\n"); return 2; }
    const auto cfg = make_cfg();
    const Pr truth = make_true((const Pr*)nullptr, body, range);
    const Fan fan = make_fan(truth, sigma_s);
    const auto& rays = fan.rays;
    std::printf("%s %s range %.1f sigma_s %g: %zu rays, %d miss\n", check.c_str(), body.c_str(), range, sigma_s, rays.endpoints.size(), fan.n_miss);
    Row row;
    row.check = check; row.body = body; row.range = num(range, 3); row.sigma = num(sigma_s, 6);
    row.n_rays = std::to_string(rays.endpoints.size()); row.n_miss = std::to_string(fan.n_miss);
    auto kfun = [&](double d) { return kernel_E(shifted(truth, d), rays, cfg); };
    std::vector<Row> rows;
    if (check == "D1" or check == "D3")
    {
        row.nodes = std::to_string(beam::detail::kConvexNodes);
        row.scan.clear();
        const double dk_val = dstar_scan(kfun, row.scan);
        row.dk = num(dk_val);
        if (check == "D1")
        {
            bool conv = true;
            row.dr = num(dstar_around([&](double d) { return ref_E(shifted(truth, d), rays, cfg, conv); }, dk_val));
            row.conv = conv ? "1" : "0";
        }
        rows.push_back(row);
    }
    else if (check == "D4")
    {
        if constexpr (std::is_same_v<Pr, prim::Box>)
        {
            auto bfun = [&](double d) { return box_E(shifted(truth, d), rays, cfg); };
            row.scan.clear();
            const double dk_val = dstar_scan(bfun, row.scan);
            row.dk = num(dk_val);
            if (std::abs(sigma_s - 0.010) < 1e-12)
            {
                bool conv = true;
                row.dr = num(dstar_around([&](double d) { return ref_E(shifted(truth, d), rays, cfg, conv); }, dk_val));
                row.conv = conv ? "1" : "0";
            }
        }
        rows.push_back(row);
    }
    else if (check == "D2")
    {
        row.nodes = std::to_string(beam::detail::kConvexNodes);
        bool conv = true;
        const double Zm = sum_z(shifted(truth, -0.01), rays, cfg, conv), Z0 = sum_z(truth, rays, cfg, conv), Zp = sum_z(shifted(truth, 0.01), rays, cfg, conv);
        const double dZ = (Zp - Zm) / 0.02, per_ray = dZ / rays.endpoints.size();
        Row a = row; a.check = "D2a"; a.conv = conv ? "1" : "0";
        a.sumZ = num(Zm) + "," + num(Z0) + "," + num(Zp);   // at d = -0.01, 0, +0.01
        a.dZ = num(dZ);
        rows.push_back(a);
        std::printf("D2a: sumZ(-.01,0,+.01) = %s, dSumZ/dd = %g (%g per ray), converged %d\n", a.sumZ.c_str(), dZ, per_ray, int(conv));
        Row b = row; b.check = "D2b";
        if (std::abs(per_ray) <= 1e-6)
        {
            std::mt19937_64 rng(1224);
            const double h = 1e-5;
            double s1 = 0.0, s2 = 0.0;
            const int S = 2000;
            std::vector<double> Zr(rays.endpoints.size());
            std::vector<RayGeom<Pr>> geo;
            for (std::size_t i = 0; i < rays.endpoints.size(); ++i) { geo.emplace_back(truth, rays, i); Zr[i] = z_ray(truth, rays, i, cfg, conv); }
            for (int k = 0; k < S; ++k)
            {
                beam::BeamRays rs = rays;
                for (std::size_t i = 0; i < rs.endpoints.size(); ++i) rs.endpoints[i] = rs.origin + sample_rho(geo[i], cfg.st, Zr[i], rng) * geo[i].u;
                const double g = (kernel_E(shifted(truth, h), rs, cfg) - kernel_E(shifted(truth, -h), rs, cfg)) / (2.0 * h);
                s1 += g; s2 += g * g;
            }
            const double mean = s1 / S, var = (s2 - S * mean * mean) / (S - 1);
            b.sm = num(mean); b.se = num(std::sqrt(var / S));
        }
        else b.sm = "skipped_nonnormalised";
        rows.push_back(b);
    }
    else { std::fprintf(stderr, "unknown check %s\n", check.c_str()); return 2; }
    write_tsv(out, rows);
    return 0;
}

// ── selftest ──
static int selftest()
{
    int bad = 0;
    auto chk = [&](bool c, const char* what) { if (not c) { std::printf("FAIL: %s\n", what); ++bad; } };
    const auto cfg = make_cfg();
    const prim::Cyl s = make_true((const prim::Cyl*)nullptr, "floor", 2.4);
    const Fan f = make_fan(s, 0.010);
    int hits = 0, miss = 0;
    double worst = 0.0, worst_miss = 0.0;
    for (const auto& e : f.rays.endpoints)
    {
        const double rho = (e - f.rays.origin).norm();
        if (std::abs(rho - kRhoMax) < 1e-9 and std::abs(prim::sdf(s, e)) > 1e-6) { ++miss; worst_miss = std::max(worst_miss, std::abs(rho - kRhoMax)); }
        else { ++hits; worst = std::max(worst, std::abs(prim::sdf(s, e))); }
    }
    std::printf("selftest: floor 2.4 m: %zu rays, %d hits (max |sdf(endpoint)| = %.3g), %d misses (max |rho - rho_max| = %.3g), n_miss reported %d\n",
                f.rays.endpoints.size(), hits, worst, miss, worst_miss, f.n_miss);
    chk(worst <= 1e-12, "hit endpoints within 1e-12 of the surface");
    chk(worst_miss <= 1e-12, "misses at rho_max");
    chk(hits > 0 and miss > 0 and miss == f.n_miss, "both counts > 0 and consistent");
    // A and B (the rho integrals of St and G) against a converged Simpson quadrature
    double eA = 0.0, eB = 0.0;
    for (double t : {0.0, 0.7, 2.4, 5.9, 6.0})
    {
        auto simpson = [&](auto&& fn, int N) { const double h = kRhoMax / N; double a = fn(0.0) + fn(kRhoMax); for (int k = 1; k < N; ++k) a += fn(k * h) * (k % 2 ? 4.0 : 2.0); return a * h / 3.0; };
        auto fa = [&](double rho) { return cfg.st.pdf(t - rho); };
        auto fb = [&](double rho) { return cfg.st.cdf(t - rho); };
        eA = std::max(eA, std::abs(simpson(fa, 400000) - A_of(cfg.st, t)));
        eB = std::max(eB, std::abs(simpson(fb, 400000) - B_of(cfg.st, t)));
    }
    std::printf("selftest: A, B analytic vs Simpson: max |diff| %.3g, %.3g\n", eA, eB);
    chk(eA < 1e-9 and eB < 1e-9, "A, B match the numerical rho integral");
    std::printf(bad ? "selftest: FAIL\n" : "selftest: PASS\n");
    return bad ? 1 : 0;
}

int main(int argc, char** argv)
{
    if (argc == 2 and std::string(argv[1]) == "selftest") return selftest();
    if (argc != 6) { std::fprintf(stderr, "usage: beam_bias_test <D1|D2|D3|D4> <bottle|floor|box> <range> <sigma_s> <out.tsv> | selftest\n"); return 2; }
    double range = 0, sigma = 0;
    if (not parse_d(argv[3], range) or not parse_d(argv[4], sigma)) { std::fprintf(stderr, "bad number\n"); return 2; }
    const std::string check = argv[1], body = argv[2], out = argv[5];
    if (body == "box") return run_case<prim::Box>(check, body, range, sigma, out);
    if (body == "bottle" or body == "floor") return run_case<prim::Cyl>(check, body, range, sigma, out);
    std::fprintf(stderr, "unknown body\n");
    return 2;
}
