// primitive.h — one primitive interface for the convex solids a card can be built from (spec 2026-12-23-cylinder-primitive).
// Pure functions in double, no engine wiring. Each primitive has a fixed parameter vector p in the ROOM frame
// (static constexpr int P); the object's model owns the map θ -> p (a P x N matrix J, like BeamPart::J). Primitives know
// nothing about θ. Three free functions, overloaded per primitive (found by ADL), each with an optional gradient in p:
//   sdf(prim, x, d_dp)                               the signed distance (exact: the closed form)
//   ray_entry(prim, o, u, t_max, hit, dt_dp, dm_dp)  first entry t along the unit ray + the silhouette margin m
//   support(prim, n, d_dp)                           the horizontal support function h(n) = max over the solid of n . x_xy
// Both primitives are convex (is_convex_v). A union of primitives is not a primitive.
//
// Parameter vectors:  Cyl p = (cx, cy, z0, z1, r);   Box p = (cx, cy, z0, z1, yaw, hx, hy)  (upright, half extents hx, hy).
//
// ── RayHit rules (binding; used by the beam kernel and the camera range term) ─────────────────────────────────────────────
// ray_entry ALWAYS fills hit.t and hit.m (and the gradients when asked); it returns true iff the ray ENTERS the solid within
// [0, t_max]. The ray is o + t u with |u| = 1.
//  • t, a hit: the first entry. The line meets the solid on [t_near, t_far]; t = t_near, hit = (0 <= t_near <= t_max). An origin
//    INSIDE the solid has t_near < 0: hit = false and t = t_near (the virtual entry behind the origin; finite).
//  • t, Cyl, no entry (the line misses the solid): the ray's closest approach to the cylinder AXIS LINE in xy, t = -(o-c).u_xy/|u_xy|^2
//    (continuous with the entry at a side graze). A vertical ray (u_xy = 0): the projection of the centre (cx, cy, (z0+z1)/2) onto
//    the ray. (If the line meets the solid but only beyond t_max, t is still the entry and hit = false.)
//  • t, Box, no entry: the slab entry, the max over the axes of the near-plane crossings (as parts_geometry's slab_entry); an axis
//    the ray is parallel to is skipped (it cannot bound the max).
//  • m, the SILHOUETTE MARGIN, positive inside the silhouette:  m = -t_max * min_{t>0} sdf(o + t u) / t.
//    The angular margin of the ray to the solid's visual cone times the reference range t_max (the caller passes the camera
//    point's range). For a convex solid and o outside it, g(t) = sdf(o+tu)/t is unimodal, h(t) = t f'(t) - f(t) is non-decreasing
//    and g' = h/t^2, so the minimiser is the root of h, found by bisection to double precision. Gradient by the envelope theorem:
//    dm/dp = -t_max * d_p sdf(x*) / t*.
//    - h(T) <= 0 at a far horizon T (a ray pointing away from the solid): g decreases to its limit 1 as t -> inf, the infimum is not
//      attained, and m = -t_max, dm/dp = 0 (the exact limit).
//    - o inside the solid (sdf(o) <= 0): g -> -inf as t -> 0. Returned: m = -sdf(o) (the penetration depth, >= 0, finite) and
//      dm/dp = -d_p sdf(o). Documented stand-in: the ray starts inside, so the margin is the depth, not an angle.
//  • Gradients: the entry t is differentiated on the surface it enters (implicit-function theorem on the side quadratic; the plane
//    for a cap / slab). At an exact side graze dt/dp is unbounded (the entry's tangent point); the beam kernel (Task 3) owns that.
//
// ── SDF notes ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
//  Cyl: q = (rho - r, |z - zc| - hz), sdf = min(max(q0, q1), 0) + |max(q, 0)|, zc = (z0+z1)/2, hz = (z1-z0)/2. On the axis
//  (rho = 0) the radial direction is undefined and the gradient's c part is 0: the point informs r, not c.
//  Box: the same form on d = (|lx| - hx, |ly| - hy, |z - zc| - hz), (lx, ly) the point in the box frame.
// support(n): n is a UNIT horizontal vector. Cyl: c.n + r. Box: c.n + hx |n.e_x| + hy |n.e_y| (e_x, e_y the yaw axes).
#pragma once
#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <Eigen/Dense>

namespace rc::ai::prim
{
struct RayHit { double t = 0.0; double m = 0.0; };

struct Cyl { double cx, cy, z0, z1, r;                         static constexpr int P = 5; };
struct Box { double cx, cy, z0, z1, yaw, hx, hy;               static constexpr int P = 7; };

template <class Pr> using Grad = Eigen::Matrix<double, Pr::P, 1>;

namespace detail
{
inline double sgn(double v) { return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0); }

// sdf from the per-axis face distances d, and its weights w = d sdf / d d (outside: the unit direction; inside: the max axis).
inline double box_form(const Eigen::Vector3d& d, Eigen::Vector3d* w)
{
    const Eigen::Vector3d o = d.cwiseMax(0.0);
    const double n = o.norm();
    int k = 0;
    d.maxCoeff(&k);
    if (w)
    {
        if (n > 0.0) *w = o / n;
        else { w->setZero(); (*w)[k] = 1.0; }
    }
    return n + std::min(d[k], 0.0);
}

// Bounding sphere (centre, radius) of each primitive: only to size the margin's search horizon.
inline void bound(const Cyl& s, Eigen::Vector3d& C, double& R)
{ C = {s.cx, s.cy, 0.5 * (s.z0 + s.z1)}; R = std::hypot(s.r, 0.5 * (s.z1 - s.z0)); }
inline void bound(const Box& s, Eigen::Vector3d& C, double& R)
{ C = {s.cx, s.cy, 0.5 * (s.z0 + s.z1)}; R = std::sqrt(s.hx * s.hx + s.hy * s.hy + 0.25 * (s.z1 - s.z0) * (s.z1 - s.z0)); }
}  // namespace detail

// ── sdf ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
inline double sdf(const Cyl& s, const Eigen::Vector3d& x, Grad<Cyl>* g = nullptr)
{
    const double dx = x.x() - s.cx, dy = x.y() - s.cy, rho = std::hypot(dx, dy);
    const double zc = 0.5 * (s.z0 + s.z1), hz = 0.5 * (s.z1 - s.z0), dz = x.z() - zc;
    const double q0 = rho - s.r, q1 = std::abs(dz) - hz;
    const double a = std::max(q0, 0.0), b = std::max(q1, 0.0), n = std::hypot(a, b);
    if (g)
    {
        Grad<Cyl> dq0 = Grad<Cyl>::Zero(), dq1 = Grad<Cyl>::Zero();
        if (rho > 0.0) { dq0[0] = -dx / rho; dq0[1] = -dy / rho; }          // on the axis the radial part is 0
        dq0[4] = -1.0;
        const double sz = detail::sgn(dz);
        dq1[2] = 0.5 - 0.5 * sz; dq1[3] = -0.5 - 0.5 * sz;
        if (n > 0.0) *g = (a * dq0 + b * dq1) / n;
        else *g = q0 >= q1 ? dq0 : dq1;
    }
    return std::min(std::max(q0, q1), 0.0) + n;
}

inline double sdf(const Box& s, const Eigen::Vector3d& x, Grad<Box>* g = nullptr)
{
    const double c = std::cos(s.yaw), sn = std::sin(s.yaw), px = x.x() - s.cx, py = x.y() - s.cy;
    const double lx = c * px + sn * py, ly = -sn * px + c * py;
    const double zc = 0.5 * (s.z0 + s.z1), hz = 0.5 * (s.z1 - s.z0), dz = x.z() - zc;
    Eigen::Vector3d w;
    const double v = detail::box_form({std::abs(lx) - s.hx, std::abs(ly) - s.hy, std::abs(dz) - hz}, g ? &w : nullptr);
    if (g)
    {
        const double sx = detail::sgn(lx), sy = detail::sgn(ly), sz = detail::sgn(dz);
        *g << w[0] * sx * (-c) + w[1] * sy * sn,                  // cx
              w[0] * sx * (-sn) + w[1] * sy * (-c),               // cy
              w[2] * (0.5 - 0.5 * sz),                            // z0
              w[2] * (-0.5 - 0.5 * sz),                           // z1
              w[0] * sx * ly + w[1] * sy * (-lx),                 // yaw
              -w[0],                                              // hx
              -w[1];                                              // hy
    }
    return v;
}

// ── the margin (generic over a convex primitive; uses only sdf and that p starts (cx, cy, z0, z1)) ───────────────────────────
// m = -t_max * min_{t>0} sdf(o+tu)/t, see the header comment. d sdf/dx = -(g_cx, g_cy, g_z0 + g_z1) for a translation-parametrised p.
template <class Pr>
double margin(const Pr& s, const Eigen::Vector3d& o, const Eigen::Vector3d& u, double t_max, Grad<Pr>* dm)
{
    Grad<Pr> g0;
    const double f0 = sdf(s, o, &g0);
    if (f0 <= 0.0) { if (dm) *dm = -g0; return -f0; }
    Eigen::Vector3d C; double R;
    detail::bound(s, C, R);
    const double T = 1.0e6 * ((C - o).norm() + R);                 // numerical horizon: the limit branch is exact to O(R / T)
    auto h = [&](double t, double* f_out, Grad<Pr>* g_out)
    {
        Grad<Pr> g;
        const double f = sdf(s, o + t * u, &g);
        const double fp = -(u.x() * g[0] + u.y() * g[1] + u.z() * (g[2] + g[3]));
        if (f_out) *f_out = f;
        if (g_out) *g_out = g;
        return t * fp - f;
    };
    if (h(T, nullptr, nullptr) <= 0.0) { if (dm) dm->setZero(); return -t_max; }   // the infimum is the limit at infinity
    double lo = 0.0, hi = T;
    for (int k = 0; k < 300 and hi - lo > 1e-15 * hi; ++k)
    {
        const double mid = 0.5 * (lo + hi);
        (h(mid, nullptr, nullptr) > 0.0 ? hi : lo) = mid;
    }
    const double ts = 0.5 * (lo + hi);
    double f, fR; Grad<Pr> gL, gR;
    const double hL = h(lo, &f, &gL), hR = h(hi, &fR, &gR);
    // Inside the solid f = max(phi_i) has creases and the minimiser generally sits ON one: h jumps over 0 there, and the derivative
    // of the min is the convex combination of the two sides' gradients that makes h vanish (Danskin / minimax). On a smooth piece
    // gL = gR and the weight is immaterial.
    const double lam = hR - hL > 0.0 ? hR / (hR - hL) : 0.5;
    if (dm) *dm = -t_max * (lam * gL + (1.0 - lam) * gR) / ts;
    return -t_max * f / ts;
}

// ── ray entry ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
inline bool ray_entry(const Cyl& s, const Eigen::Vector3d& o, const Eigen::Vector3d& u, double t_max, RayHit& hit,
                      Grad<Cyl>* dt_dp = nullptr, Grad<Cyl>* dm_dp = nullptr)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double ox = o.x() - s.cx, oy = o.y() - s.cy;
    const double a = u.x() * u.x() + u.y() * u.y(), b = ox * u.x() + oy * u.y(), cc = ox * ox + oy * oy - s.r * s.r;
    // the side interval [ts_n, ts_f] and the slab interval [tz_n, tz_f]; ok_* false = the line never meets that set
    bool ok_s = true, ok_z = true;
    double ts_n = -inf, ts_f = inf, tz_n = -inf, tz_f = inf;
    if (a > 0.0)
    {
        const double disc = b * b - a * cc;
        if (disc >= 0.0) { const double q = std::sqrt(disc); ts_n = (-b - q) / a; ts_f = (-b + q) / a; }
        else ok_s = false;
    }
    else ok_s = cc <= 0.0;
    if (u.z() != 0.0)
    {
        const double ta = (s.z0 - o.z()) / u.z(), tb = (s.z1 - o.z()) / u.z();
        tz_n = std::min(ta, tb); tz_f = std::max(ta, tb);
    }
    else ok_z = o.z() >= s.z0 and o.z() <= s.z1;
    const double tn = std::max(ts_n, tz_n), tf = std::min(ts_f, tz_f);
    const bool line_hits = ok_s and ok_z and tn <= tf;
    Grad<Cyl> dt = Grad<Cyl>::Zero();
    if (line_hits)
    {
        hit.t = tn;
        if (dt_dp)
        {
            if (ts_n >= tz_n)
            {   // the side: F(t, p) = |o_xy + t u_xy - c|^2 - r^2 = 0,  dt/dp = -F_p / F_t
                const double wx = ox + tn * u.x(), wy = oy + tn * u.y(), Ft = 2.0 * (u.x() * wx + u.y() * wy);
                dt[0] = 2.0 * wx / Ft; dt[1] = 2.0 * wy / Ft; dt[4] = 2.0 * s.r / Ft;
            }
            else
            {   // a cap plane z = z_k, t = (z_k - o_z)/u_z, the near one (z0 if rising, else z1)
                dt[u.z() > 0.0 ? 2 : 3] = 1.0 / u.z();
            }
        }
    }
    else if (a > 0.0)
    {
        hit.t = -b / a;
        dt[0] = u.x() / a; dt[1] = u.y() / a;
    }
    else
    {
        const double zm = 0.5 * (s.z0 + s.z1);
        hit.t = (s.cx - o.x()) * u.x() + (s.cy - o.y()) * u.y() + (zm - o.z()) * u.z();
        dt[0] = u.x(); dt[1] = u.y(); dt[2] = dt[3] = 0.5 * u.z();
    }
    if (dt_dp) *dt_dp = dt;
    hit.m = margin(s, o, u, t_max, dm_dp);
    return line_hits and tn >= 0.0 and tn <= t_max;
}

inline bool ray_entry(const Box& s, const Eigen::Vector3d& o, const Eigen::Vector3d& u, double t_max, RayHit& hit,
                      Grad<Box>* dt_dp = nullptr, Grad<Box>* dm_dp = nullptr)
{
    constexpr double inf = std::numeric_limits<double>::infinity();
    const double c = std::cos(s.yaw), sn = std::sin(s.yaw), px = o.x() - s.cx, py = o.y() - s.cy;
    const double zc = 0.5 * (s.z0 + s.z1), hz = 0.5 * (s.z1 - s.z0);
    const double oo[3] = {c * px + sn * py, -sn * px + c * py, o.z() - zc};
    const double uu[3] = {c * u.x() + sn * u.y(), -sn * u.x() + c * u.y(), u.z()};
    const double hh[3] = {s.hx, s.hy, hz};
    double tn = -inf, tf = inf, sg_at = 1.0;
    int ax = -1;
    bool parallel_out = false;
    for (int k = 0; k < 3; ++k)
    {
        if (uu[k] == 0.0) { parallel_out = parallel_out or std::abs(oo[k]) > hh[k]; continue; }
        const double ta = (-hh[k] - oo[k]) / uu[k], tb = (hh[k] - oo[k]) / uu[k];
        tf = std::min(tf, std::max(ta, tb));
        if (std::min(ta, tb) > tn) { tn = std::min(ta, tb); ax = k; sg_at = detail::sgn(uu[k]); }
    }
    hit.t = tn;
    if (dt_dp)
    {
        Grad<Box> dt = Grad<Box>::Zero();
        const double sg = sg_at;
        if (ax == 2) { dt[2] = (0.5 + 0.5 * sg) / uu[2]; dt[3] = (0.5 - 0.5 * sg) / uu[2]; }
        else if (ax == 0)
        {   // t = (-sg hx - oL_x)/uL_x
            dt[0] = c / uu[0];                                           // -d oL_x/dcx = c (u does not depend on c)
            dt[1] = sn / uu[0];
            dt[4] = (-oo[1] - tn * uu[1]) / uu[0];
            dt[5] = -sg / uu[0];
        }
        else if (ax == 1)
        {   // t = (-sg hy - oL_y)/uL_y
            dt[0] = -sn / uu[1];
            dt[1] = c / uu[1];
            dt[4] = (oo[0] + tn * uu[0]) / uu[1];
            dt[6] = -sg / uu[1];
        }
        *dt_dp = dt;
    }
    hit.m = margin(s, o, u, t_max, dm_dp);
    const bool line_hits = not parallel_out and ax >= 0 and tn <= tf;
    return line_hits and tn >= 0.0 and tn <= t_max;
}

// ── support ───────────────────────────────────────────────────────────────────────────────────────────────────────────────
inline double support(const Cyl& s, const Eigen::Vector2d& n, Grad<Cyl>* g = nullptr)
{
    if (g) { g->setZero(); (*g)[0] = n.x(); (*g)[1] = n.y(); (*g)[4] = 1.0; }
    return s.cx * n.x() + s.cy * n.y() + s.r;
}

inline double support(const Box& s, const Eigen::Vector2d& n, Grad<Box>* g = nullptr)
{
    const double c = std::cos(s.yaw), sn = std::sin(s.yaw);
    const double ax = n.x() * c + n.y() * sn, ay = -n.x() * sn + n.y() * c;           // n in the box frame
    if (g)
    {
        g->setZero();
        (*g)[0] = n.x(); (*g)[1] = n.y();
        (*g)[4] = s.hx * detail::sgn(ax) * ay + s.hy * detail::sgn(ay) * (-ax);
        (*g)[5] = std::abs(ax); (*g)[6] = std::abs(ay);
    }
    return s.cx * n.x() + s.cy * n.y() + s.hx * std::abs(ax) + s.hy * std::abs(ay);
}

// ── the interface ───────────────────────────────────────────────────────────────────────────────────────────────────────────
template <class T>
concept Primitive = requires(const T& s, const Eigen::Vector3d& x, const Eigen::Vector2d& n, double d, RayHit& h,
                             Eigen::Matrix<double, T::P, 1>* g)
{
    { T::P } -> std::convertible_to<int>;
    { sdf(s, x, g) } -> std::same_as<double>;
    { ray_entry(s, x, x, d, h, g, g) } -> std::same_as<bool>;
    { support(s, n, g) } -> std::same_as<double>;
};

// Both primitives are convex; unions are not primitives.
template <Primitive Pr> inline constexpr bool is_convex_v = true;
}  // namespace rc::ai::prim
