// focus_selector.h — which object most likely constrains the route ahead (pure: Eigen + std only).
//
// r_k = max over swept poses of  p_k * N(0, pos_cov_k)-mass of M,  M = body ⊕ (−object_k)
// (the object, shifted by delta ~ N(0,cov), touches the body iff delta lies in the Minkowski difference).
// Polygons may arrive CW or CCW; every polygon is normalised to its CCW convex hull here (non-convex input
// is replaced by its convex hull — the shapes involved, boxes/discs/footprint hull, are convex anyway).
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace rc::focus
{
namespace detail
{
using V2 = Eigen::Vector2d;
inline double cross(const V2& a, const V2& b) { return a.x() * b.y() - a.y() * b.x(); }

// Andrew's monotone chain; CCW, no collinear points.
inline std::vector<V2> hull_ccw(std::vector<V2> p)
{
    std::ranges::sort(p, [](const V2& a, const V2& b) { return a.x() < b.x() or (a.x() == b.x() and a.y() < b.y()); });
    p.erase(std::ranges::unique(p, [](const V2& a, const V2& b) { return a == b; }).begin(), p.end());
    if (p.size() < 3) return p;
    std::vector<V2> h(2 * p.size());
    size_t k = 0;
    for (size_t i = 0; i < p.size(); ++i)
    {
        while (k >= 2 and cross(h[k - 1] - h[k - 2], p[i] - h[k - 2]) <= 0) --k;
        h[k++] = p[i];
    }
    for (size_t i = p.size() - 1, t = k + 1; i-- > 0;)
    {
        while (k >= t and cross(h[k - 1] - h[k - 2], p[i] - h[k - 2]) <= 0) --k;
        h[k++] = p[i];
    }
    h.resize(k - 1);
    return h;
}

// 16-node Gauss–Legendre on [-1,1]: positive half (nodes symmetric).
inline constexpr double GL_X[8] = {0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
                                   0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499};
inline constexpr double GL_W[8] = {0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
                                   0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541};
}  // namespace detail

// N(0,cov)-mass of a convex polygon (any orientation; hulled to CCW).
inline double gaussian_polygon_mass(const std::vector<Eigen::Vector2d>& poly, const Eigen::Matrix2d& cov)
{
    using namespace detail;
    const auto P = hull_ccw(poly);
    if (P.size() < 3) return 0.0;
    Eigen::LLT<Eigen::Matrix2d> llt(cov);
    if (llt.info() != Eigen::Success)
    {   // degenerate covariance: the delta is exactly 0 -> indicator of "0 inside"
        for (size_t i = 0; i < P.size(); ++i)
            if (cross(P[(i + 1) % P.size()] - P[i], -P[i]) < 0) return 0.0;
        return 1.0;
    }
    const Eigen::Matrix2d L = llt.matrixL();
    std::vector<V2> Z;
    Z.reserve(P.size());
    for (const auto& p : P) Z.emplace_back(L.triangularView<Eigen::Lower>().solve(p));   // whiten
    double mass = 0.0;
    for (size_t i = 0; i < Z.size(); ++i)
    {
        const V2 a = Z[i], b = Z[(i + 1) % Z.size()];
        const double cab = cross(a, b);
        if (cab == 0.0) continue;                                    // origin on the edge's line: empty triangle
        const double dth = std::atan2(cab, a.dot(b));                // signed sweep a -> b, |dth| < pi
        const V2 e = b - a;
        const double th0 = std::atan2(a.y(), a.x());
        double s = 0.0;
        for (int j = 0; j < 8; ++j)
            for (double sg : {-1.0, 1.0})
            {
                const double t = th0 + dth * 0.5 * (1.0 + sg * GL_X[j]);
                const V2 u(std::cos(t), std::sin(t));
                const double rho = cab / cross(u, e);                // distance along u from 0 to the edge line
                s += GL_W[j] * (1.0 - std::exp(-0.5 * rho * rho));
            }
        mass += s * 0.5 * dth / (2.0 * M_PI);                        // GL half-interval scale * |dth| sign carried by dth
    }
    return std::clamp(mass, 0.0, 1.0);
}

// Convex hull (CCW) of { b - o }.
inline std::vector<Eigen::Vector2d> minkowski_difference(const std::vector<Eigen::Vector2d>& body,
                                                         const std::vector<Eigen::Vector2d>& object)
{
    std::vector<Eigen::Vector2d> d;
    d.reserve(body.size() * object.size());
    for (const auto& b : body)
        for (const auto& o : object) d.push_back(b - o);
    return detail::hull_ccw(std::move(d));
}

struct ObjectIn
{
    std::int64_t node_id;
    std::string name;
    std::vector<Eigen::Vector2f> polygon;
    float risk_nats;          // -log(1-p); +inf = certain
    Eigen::Matrix2f pos_cov;
};

struct ObjectOut
{
    std::int64_t node_id;
    std::string name;
    double p_exist, pos_var_m2, r_touch, s_peak_m;
    double cx, cy;              // vertex mean of the object's polygon (the frame of the route); NaN for an empty polygon
    double q_zone, s_enter_m;   // zone probability (object within R of the robot centre) and s of first entry; NaN without poses
    bool path_focus, target_focus;
};

// N = 24 polygon circumscribed about the disc of radius R, centred at the origin (edge midpoints at R).
inline std::vector<Eigen::Vector2d> zone_disc(double radius_m)
{
    constexpr int N = 24;
    const double rv = radius_m / std::cos(M_PI / N);
    std::vector<Eigen::Vector2d> d;
    d.reserve(N);
    for (int i = 0; i < N; ++i) d.emplace_back(rv * std::cos(2.0 * M_PI * i / N), rv * std::sin(2.0 * M_PI * i / N));
    return d;
}

inline bool plan_matches(std::string_view node_name, std::string_view plan_target)
{
    return not plan_target.empty() and (node_name == plan_target or node_name.starts_with(std::string(plan_target) + "@"));
}

// route_samples: world-frame polyline; progress_m/lookahead_m: arc length along it (chord length from sample 0).
// place_body(pos, yaw) returns the robot footprint hull placed in the world.
inline std::vector<ObjectOut> select(const std::vector<Eigen::Vector2f>& route_samples, double progress_m, double lookahead_m,
                                     const std::function<std::vector<Eigen::Vector2f>(const Eigen::Vector2f&, float)>& place_body,
                                     const std::vector<ObjectIn>& objects, std::string_view plan_target, double zone_radius_m)
{
    using namespace detail;
    struct Pose { Eigen::Vector2f pos; float yaw; double s; };
    std::vector<Pose> poses;
    const size_t n = route_samples.size();
    if (n >= 2)
    {
        std::vector<double> S(n, 0.0);
        for (size_t i = 1; i < n; ++i) S[i] = S[i - 1] + double((route_samples[i] - route_samples[i - 1]).norm());
        auto yaw_at = [&](size_t i) {
            const Eigen::Vector2f d = (i + 1 < n) ? route_samples[i + 1] - route_samples[i] : route_samples[i] - route_samples[i - 1];
            return std::atan2(d.y(), d.x());
        };
        if (progress_m <= S[n - 1])
        {
            // exact pose at progress (interpolated on the segment containing it)
            size_t i = 0;
            while (i + 2 < n and S[i + 1] < progress_m) ++i;
            const double seg = S[i + 1] - S[i];
            const double f = seg > 0 ? std::clamp((progress_m - S[i]) / seg, 0.0, 1.0) : 0.0;
            poses.push_back({route_samples[i] + float(f) * (route_samples[i + 1] - route_samples[i]), yaw_at(i), progress_m});
            for (size_t j = 0; j < n; ++j)
                if (S[j] > progress_m and S[j] <= progress_m + lookahead_m) poses.push_back({route_samples[j], yaw_at(j), S[j]});
        }
    }

    // body hulls once per pose
    std::vector<std::vector<V2>> bodies;
    bodies.reserve(poses.size());
    for (const auto& ps : poses)
    {
        std::vector<V2> b;
        for (const auto& q : place_body(ps.pos, ps.yaw)) b.emplace_back(q.cast<double>());
        bodies.push_back(std::move(b));
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<V2> disc = zone_disc(zone_radius_m);
    double disc_ext = 0.0;
    for (const auto& v : disc) disc_ext = std::max(disc_ext, std::max(std::abs(v.x()), std::abs(v.y())));
    std::vector<ObjectOut> out;
    out.reserve(objects.size());
    for (const auto& o : objects)
    {
        ObjectOut r{o.node_id, o.name, 0.0, double(o.pos_cov(0, 0)) + double(o.pos_cov(1, 1)), nan, nan, nan, nan, nan, nan, false, plan_matches(o.name, plan_target)};
        if (not o.polygon.empty())
        {
            Eigen::Vector2d m = Eigen::Vector2d::Zero();
            for (const auto& q : o.polygon) m += q.cast<double>();
            m /= double(o.polygon.size());
            r.cx = m.x();
            r.cy = m.y();
        }
        r.p_exist = std::isinf(o.risk_nats) ? 1.0 : -std::expm1(-double(o.risk_nats));
        if (not poses.empty() and not o.polygon.empty())   // an empty polygon has no geometry: NaN r/q, never a slot
        {
            std::vector<V2> op;
            for (const auto& q : o.polygon) op.emplace_back(q.cast<double>());
            const Eigen::Matrix2d cov = o.pos_cov.cast<double>();
            double best = 0.0, s_best = poses.front().s, q_best = 0.0, s_enter = nan;
            // EXACT CULL, not a gate: the N(0,cov) mass of body (-) object is at most Q(gap / sigma_max), gap = distance between the two
            // bounding boxes (a lower bound on the true separation). Beyond 9 sigma that is < 1e-18, below the quadrature's own double
            // round-off, so skipping the pair changes nothing the log can resolve (and a zero covariance with gap > 0 is exactly 0).
            const double sig_max = std::sqrt(std::max(0.0, Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d>(cov).eigenvalues().maxCoeff()));
            Eigen::Vector2d olo = op.front(), ohi = op.front();
            for (const auto& v : op) { olo = olo.cwiseMin(v); ohi = ohi.cwiseMax(v); }
            for (size_t k = 0; k < poses.size(); ++k)
            {
                {   // zone: disc centred on the pose centre, same exact 9-sigma cull with the disc's box
                    const V2 c = poses[k].pos.cast<double>();
                    const double zx = std::max({0.0, c.x() - disc_ext - ohi.x(), olo.x() - (c.x() + disc_ext)});
                    const double zy = std::max({0.0, c.y() - disc_ext - ohi.y(), olo.y() - (c.y() + disc_ext)});
                    if (std::hypot(zx, zy) <= 9.0 * sig_max)
                    {
                        std::vector<V2> dk = disc;
                        for (auto& v : dk) v += c;
                        const double q = r.p_exist * gaussian_polygon_mass(minkowski_difference(dk, op), cov);
                        q_best = std::max(q_best, q);
                        if (std::isnan(s_enter) and q > 0.5) s_enter = poses[k].s;
                    }
                }
                Eigen::Vector2d blo = bodies[k].front(), bhi = blo;
                for (const auto& v : bodies[k]) { blo = blo.cwiseMin(v); bhi = bhi.cwiseMax(v); }
                const double gx = std::max({0.0, blo.x() - ohi.x(), olo.x() - bhi.x()});
                const double gy = std::max({0.0, blo.y() - ohi.y(), olo.y() - bhi.y()});
                if (std::hypot(gx, gy) > 9.0 * sig_max) continue;
                const double m = r.p_exist * gaussian_polygon_mass(minkowski_difference(bodies[k], op), cov);
                if (m > best) { best = m; s_best = poses[k].s; }
            }
            r.r_touch = best;
            r.s_peak_m = s_best;
            r.q_zone = q_best;
            r.s_enter_m = s_enter;
        }
        out.push_back(std::move(r));
    }
    // path slot: the first object the robot reaches (smallest s_enter; ties -> larger q_zone, then lower node_id)
    int best = -1;
    for (size_t i = 0; i < out.size(); ++i)
    {
        if (std::isnan(out[i].s_enter_m)) continue;
        if (best < 0 or out[i].s_enter_m < out[best].s_enter_m or
            (out[i].s_enter_m == out[best].s_enter_m and
             (out[i].q_zone > out[best].q_zone or (out[i].q_zone == out[best].q_zone and out[i].node_id < out[best].node_id))))
            best = int(i);
    }
    if (best >= 0) out[best].path_focus = true;
    return out;
}
}  // namespace rc::focus
