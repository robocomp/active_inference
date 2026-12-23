// Beam gradient check at edges (owner 12-23; external study §1: analytic 40.8 vs FD 90.1 at truth).
// Box 1.80 x 1.00 x 0.80, front at y = 0, floor-standing; Helios-like lattice from (0,-2.4,0.4); per-ray analytic gradient
// (accumulate_beam_rays<6>, single ray) vs central differences of beam_rays_energy; the convex kernel (FD-verified, Task 3) as a control.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <algorithm>
#include <Eigen/Dense>
#include "ai_belief/beam_ray.h"
#include "ai_belief/primitive.h"
#include "ai_belief/beam_convex.h"
namespace beam = rc::ai::beam; namespace prim = rc::ai::prim;
using V6 = Eigen::Matrix<double, 6, 1>;
static beam::BeamPart part_of(const V6& t)   // θ = (cx, cy, H, w, h, yaw)
{
    beam::BeamPart p; p.c = {t[0], t[1], 0.5 * t[2]}; p.yaw = t[5]; p.half = {0.5 * t[3], 0.5 * t[4], 0.5 * t[2]};
    p.J.setZero(); p.J(0, 0) = 1; p.J(1, 1) = 1; p.J(2, 2) = 0.5; p.J(3, 5) = 1; p.J(4, 3) = 0.5; p.J(5, 4) = 0.5; p.J(6, 2) = 0.5;
    return p;
}
static prim::Box box_of(const V6& t) { return {t[0], t[1], 0.0, t[2], t[5], 0.5 * t[3], 0.5 * t[4]}; }
static Eigen::Matrix<double, 7, 6> Jbox()
{   // p = (cx, cy, z0, z1, yaw, hx, hy) ← θ
    Eigen::Matrix<double, 7, 6> J = Eigen::Matrix<double, 7, 6>::Zero();
    J(0, 0) = 1; J(1, 1) = 1; J(3, 2) = 1; J(4, 5) = 1; J(5, 3) = 0.5; J(6, 4) = 0.5; return J;
}
static double ray_box(const Eigen::Vector3d& o, const Eigen::Vector3d& u, const V6& t)
{
    prim::RayHit h; return prim::ray_entry(box_of(t), o, u, 1e3, h) ? h.t : INFINITY;
}
int main()
{
    const auto cfg = beam::BeamConfig::make(*beam::StudentT::make(2500.0, 0.05));
    V6 T; T << 0.0, 0.5, 0.80, 1.80, 1.00, 0.0;   // front at y = 0
    const Eigen::Vector3d o(0.0, -2.4, 0.4);
    const char* nm[6] = {"cx", "cy", "H", "w", "h", "yaw"};
    std::mt19937_64 rng(1223); std::normal_distribution<double> N01;
    std::printf("phase,noise,class,n,dof,g_an,g_fd,absdiff\n");
    // per-class tallies over all phases
    struct Tally { long n = 0, bad = 0; double worst = 0; } tal[2][3];
    double tot_an[2][6] = {}, tot_fd[2][6] = {}, tot_cv[2][6] = {};
    for (int noise = 0; noise < 2; ++noise)
    for (int ph = 0; ph < 16; ++ph)
    {
        beam::BeamRays R; R.origin = o; R.rho_max = 6.0; R.sigma_s = 0.01;
        for (int ring = 0; ring < 32; ++ring)
        {
            const double el = (-15.0 + ring * (30.0 / 31.0)) * M_PI / 180.0;
            for (double az = -30.0 + ph * 0.4 / 16.0; az <= 30.0; az += 0.4)
            {
                const double a = az * M_PI / 180.0;
                const Eigen::Vector3d u(std::sin(a) * std::cos(el), std::cos(a) * std::cos(el), std::sin(el));
                double tb = ray_box(o, u, T), tf = u.z() < 0 ? -o.z() / u.z() : INFINITY, tw = u.y() > 0 ? (2.0 - o.y()) / u.y() : INFINITY;
                double t = std::min({tb, tf, tw}); if (not std::isfinite(t) or t >= 6.0) continue;
                if (noise) t += 0.02 * N01(rng);
                R.endpoints.push_back(o + t * u); R.m.push_back(tb <= std::min(tf, tw) ? 0.9 : 0.02);
            }
        }
        // whole-set gradient: analytic, FD, convex control
        Eigen::Matrix<double, 6, 6> W = Eigen::Matrix<double, 6, 6>::Zero(); V6 g = V6::Zero(); double E = 0;
        const beam::BeamPart P0 = part_of(T); std::vector<beam::BeamPart> PS{P0};
        beam::accumulate_beam_rays<6>(PS, R, cfg, W, g, &E);
        Eigen::Matrix<double, 6, 6> Wc = Eigen::Matrix<double, 6, 6>::Zero(); V6 gc = V6::Zero(); double Ec = 0;
        beam::accumulate_beam_rays_convex<prim::Box, 6>(box_of(T), Jbox(), R, cfg, &Wc, &gc, &Ec);
        for (int k = 0; k < 6; ++k)
        {
            const double h = k == 5 ? 1e-6 : 1e-6;
            V6 tp = T, tm = T; tp[k] += h; tm[k] -= h;
            std::vector<beam::BeamPart> pp{part_of(tp)}, pm{part_of(tm)};
            const double fd = (beam::beam_rays_energy(pp, R, cfg) - beam::beam_rays_energy(pm, R, cfg)) / (2 * h);
            tot_an[noise][k] += g[k]; tot_fd[noise][k] += fd; tot_cv[noise][k] += gc[k];
            if (ph == 0 and k == 5) { const V6 st = -W.ldlt().solve(g); std::printf("# phase0 noise%d Newton step at truth (mm, mdeg): cx %.2f cy %.2f H %.2f w %.2f h %.2f yaw %.2f  front-face shift %.2f mm\n", noise, 1e3*st[0], 1e3*st[1], 1e3*st[2], 1e3*st[3], 1e3*st[4], 1e3*st[5]*180/M_PI, 1e3*(st[1]-0.5*st[4])); }
            if (ph == 0) std::printf("# phase0 noise%d %s: analytic %.4f  fd %.4f  convex %.4f  (E %.3f, E_convex %.3f)\n", noise, nm[k], g[k], fd, gc[k], E, Ec);
        }
        // per ray
        for (std::size_t i = 0; i < R.endpoints.size(); ++i)
        {
            beam::BeamRays one; one.origin = o; one.rho_max = R.rho_max; one.sigma_s = R.sigma_s;
            one.endpoints = {R.endpoints[i]}; one.m = {R.m[i]};
            const Eigen::Vector3d u = (R.endpoints[i] - o).normalized(); const double rho = (R.endpoints[i] - o).norm();
            prim::RayHit hh; (void)prim::ray_entry(box_of(T), o, u, rho, hh);
            const int cls = hh.m > 0.03 ? 0 : hh.m >= -0.03 ? 1 : 2;   // inside the silhouette / within 3σ_s of an edge / outside
            Eigen::Matrix<double, 6, 6> W1 = Eigen::Matrix<double, 6, 6>::Zero(); V6 g1 = V6::Zero(); double E1 = 0;
            beam::accumulate_beam_rays<6>(PS, one, cfg, W1, g1, &E1);
            bool bad = false; double worst = 0;
            for (int k = 0; k < 6; ++k)
            {
                const double h = 1e-6; V6 tp = T, tm = T; tp[k] += h; tm[k] -= h;
                std::vector<beam::BeamPart> pp{part_of(tp)}, pm{part_of(tm)};
                const double fd = (beam::beam_rays_energy(pp, one, cfg) - beam::beam_rays_energy(pm, one, cfg)) / (2 * h);
                const double ad = std::abs(g1[k] - fd), rel = ad / std::max(1.0, std::abs(fd));
                worst = std::max(worst, rel); bad = bad or rel > 1e-3;
                if (rel > 1e-3) std::printf("%d,%d,%d,%zu,%s,%.6g,%.6g,%.3g\n", ph, noise, cls, i, nm[k], g1[k], fd, ad);
            }
            auto& t = tal[noise][cls]; ++t.n; t.bad += bad; t.worst = std::max(t.worst, worst);
        }
    }
    const char* cn[3] = {"inside silhouette", "edge |m|<=3sigma", "outside"};
    for (int noise = 0; noise < 2; ++noise)
    {
        std::printf("# noise %d: rays with any DOF |g_an - g_fd| > 1e-3·max(1,|g_fd|):\n", noise);
        for (int c = 0; c < 3; ++c) std::printf("#   %-18s %ld / %ld  (worst rel %.3g)\n", cn[c], tal[noise][c].bad, tal[noise][c].n, tal[noise][c].worst);
        std::printf("#   summed over 16 phases: dof analytic / fd / convex\n");
        for (int k = 0; k < 6; ++k) std::printf("#     %-3s %12.4f %12.4f %12.4f\n", nm[k], tot_an[noise][k], tot_fd[noise][k], tot_cv[noise][k]);
    }
}
