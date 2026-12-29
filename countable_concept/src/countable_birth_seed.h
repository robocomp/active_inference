/*
 * countable_birth_seed.h — the birth's seed placement (F1 round 9 a): the cold-start footprint, or the back on the nearest wall
 * for a class that declares a back-face attachment (rc::birth_on_wall). Pure (no DSR): the fitter calls rc::seed_birth with its
 * nearest-wall query, and birth_seed_rule_test calls it on synthetic clouds.
 */
#pragma once

#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <algorithm>
#include <format>
#include <print>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "countable_belief.h"
#include "countable_birth_footprint.h"
#include "countable_config.h"
#include "countable_vertical_span.h"
#include "countable_room_walls.h"
#include "countable_wall_mount.h"
#include "countable_containment.h"
#include <array>
#include "../../common/ai_belief/parts_geometry.h"

namespace rc {

using NearestWall = std::function<WallRef(const Eigen::Vector2f&)>;

// BIRTH ON THE PRIORS. A wall-standing object's first view is its FRONT; the principal-axis yaw of that view is
// noise on a near-square footprint and the depth is unseen. So the birth takes what the priors already know
// (spec 7c.8 rev 3.3.14, rc::birth_footprint):
//  · the wall: the one nearest the cloud (the class prior says it stands against one — WallFlushPrior);
//  · yaw: back face onto that wall, front into the room (local +Y = back = −n);
//  · width/depth: the CLASS MEANS. The cloud's extent is not the object's: a mask that took in a neighbour
//    (live14fixA: 2.46 m for a 0.51 m nightstand) seeded a 2.13 m-deep box under the old depth-band rule;
//  · centre: the cloud's middle along the wall, half the class depth in from it;
//  · the cloud's extent widens the first update's POSITION covariance instead (F1.3): along the wall (w̄ − E)²/12 for
//    either sign (a cloud wider than the class, or one clipped/partial and shorter); across it max(0, E − h̄)²/12 (the
//    centre across is set by the wall, so only a cloud reaching deeper than the class says the object may stand off);
//  · H: NOT here — re-derived after the belief is built (CountableBelief::seed_height, F1 round 6.2: the class-prior MAP
//    with the top of the points the box explains, box-vs-headboard shares at this born pose).
// Not a gate on the fit: the belief starts here and the data then moves and sizes it.
// The wall seed's ingredients: the banded cloud's moment centre, the wall nearest it, and the footprint on that wall.
struct WallSeed
{
    rc::BirthFootprint bf; WallRef w; Eigen::Vector2f c = Eigen::Vector2f::Zero();
    // WF1 round 1 (review I4): the first view's say on the four face modes relative to this seed (log P(mode m)/P(mode 0), mode m = the
    // seed turned m·π/2), from the wall hypotheses' posterior; zeros = no say (BASE's nearest wall)
    Eigen::Vector4f mode_logodds = Eigen::Vector4f::Zero();
    float map_p = 1.0f;   // WF1 r2: the MAP wall's posterior among the hypotheses (1 = nearest wall, BASE)
};
inline std::optional<WallSeed> wall_seed(const std::vector<Eigen::Vector3f>& pts, float z_lo, float z_hi, const CountableConfig& cfg,
                                         const NearestWall& nearest_wall)
{
    std::vector<Eigen::Vector2f> xy;
    for (const auto& p : pts) if (p.z() >= z_lo and p.z() <= z_hi) xy.emplace_back(p.x(), p.y());
    if (xy.size() < 10) return std::nullopt;
    Eigen::Vector2f c = Eigen::Vector2f::Zero();
    for (const auto& q : xy) c += q;
    c /= static_cast<float>(xy.size());
    const WallRef w = nearest_wall(c);
    if (not w.ok) return std::nullopt;
    const float prior_d = cfg.ai2_prior_depth_m > 0.0f ? cfg.ai2_prior_depth_m : cfg.ai2_prior_footprint_m;
    const rc::BirthFootprint bf = rc::birth_footprint(xy, w.p, w.n, cfg.ai2_prior_footprint_m, prior_d, 0.0f);   // the EXCESS; the belief adds its σ_pos²
    if (not bf.ok) return std::nullopt;
    return WallSeed{bf, w, c};
}

inline void apply_wall_seed(CountableBeliefState& s0, const WallSeed& ws, const std::string& name)
{
    const auto& bf = ws.bf;
    s0.w = bf.w; s0.h = bf.h; s0.yaw = bf.yaw;
    s0.cx = bf.centre.x(); s0.cy = bf.centre.y();
    std::print("[{}] birth on priors: wall n=({:.2f},{:.2f}) → yaw={:.1f}° w={:.2f} h={:.2f} (class means) centre ({:.2f},{:.2f}) "
               "[cloud centre ({:.2f},{:.2f}), extent along {:.2f} across {:.2f} → extra pos std along {:.3f} across {:.3f}]\n",
               name, ws.w.n.x(), ws.w.n.y(), s0.yaw * 57.29578f, s0.w, s0.h, s0.cx, s0.cy, ws.c.x(), ws.c.y(), bf.extent_t, bf.extent_n,
               std::sqrt(bf.var_t), std::sqrt(bf.var_n));
}

// log N(r; 0, v). v = 0 is a point mass (+inf at r = 0, −inf elsewhere): the arithmetic of a degenerate variance, not a cutoff.
inline double log_normal_1d(double r, double v)
{
    if (not (v > 0.0)) return r == 0.0 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
    return -0.5 * r * r / v - 0.5 * std::log(2.0 * M_PI * v);
}

// ── The first view (CB1): what the birth knows about HOW the cloud was seen ───────────────────────────────────────────────────
// The camera origin at the mask's capture stamp (room frame), the robot's pose covariance there (x, y, ψ: the robot→room edge's
// rt_covariance, CountableFitter::pose_at_stamp) and the room's extent along the wall normal through the cloud (wall to the
// opposite boundary of the room polygon). have_cam = false ⇒ nothing to render: the comparison is BASE's (F2), bit for bit.
struct BirthView
{
    bool            have_cam = false;
    Eigen::Vector3f cam = Eigen::Vector3f::Zero();
    bool            have_pose = false;
    Eigen::Matrix3d sigma_pose = Eigen::Matrix3d::Zero();
    Eigen::Vector2f robot_xy = Eigen::Vector2f::Zero();
    // the room's extent along a wall's inward normal (the fitter's room polygon); empty or ≤ 0 ⇒ unknown (BASE's free term)
    std::function<float(const WallRef&)> room_span;
    // WF1: the room's outline (room frame) and id — every edge is a wall hypothesis for the attachment (wall_seed_viewed). Empty ⇒
    // the nearest wall to the cloud (BASE).
    std::vector<Eigen::Vector2f> room_polygon;
    std::uint64_t room_id = 0;
};

// The class's MODEL solid (the manifest's [[shape.part]] union for solid = "parts", else the whole box, ∪ the back panel), at the
// class proportions' means — the same table the belief builds (CountableBeliefParams::parts_table), so a class with no parts
// model renders as its box (parts::sdf's envelope branch), which is the fallback the brief asks for.
struct BirthSolid
{
    std::vector<double> q;   // the class proportions' values (mean, or ±σ for the propagation)
    rc::ai::parts::Table table(const CountableConfig& cfg) const
    {
        rc::ai::parts::Table T{std::span<const rc::manifest::ShapePart>(cfg.shape_parts), cfg.solid_parts, cfg.ai2_headboard_h_m,
                               cfg.ai2_headboard_t_m};
        T.q = std::span<const double>(q);
        T.n_q = static_cast<int>(q.size());
        return T;
    }
};

// The observed statistic, PREDICTED: the middle (p5 + p95)/2 across the wall of the cloud a body θ would return along the first
// view's rays. The rays are the observed points' own directions from the camera (the mask's silhouette, the observed depths
// unused), each marched to the body's surface (sphere tracing on parts::sdf, exact for a union of boxes); a ray that misses the
// body returns nothing (the visible surface only). Each hit carries the camera's isotropic on-surface noise σ_n
// (Model.AI2SigmaBaseM, the engine's own per-point σ — no range term), so the predicted percentiles are those of the mixture
// Σ N(b_i, σ_n²); their sampling variance q(1−q)/(N f(x_q)²) (N = the observed points in the band, f the mixture density) is the
// spread of the OBSERVED middle about its expectation.
struct RenderedMiddle { bool ok = false; double mid = 0.0, var_stat = 0.0; int n_hit = 0; };
inline RenderedMiddle render_middle(const std::vector<Eigen::Vector3f>& pts, const Eigen::Vector3f& cam, const CountableBeliefState& th,
                                    const rc::ai::parts::Table& T, const rc::countable::VerticalSpan& span, const WallRef& w,
                                    float z_lo, float z_hi, double sigma_n, int n_obs)
{
    RenderedMiddle out;
    const Eigen::Vector3f c(th.cx, th.cy, span.zc(th.H));
    const float rad = 0.5f * std::sqrt(th.w * th.w + th.h * th.h + span.height(th.H) * span.height(th.H));
    const float rad_t = rad + 0.5f * std::max(0.0f, T.panel_h_m);   // the panel stands on the floor, it can reach above a hanging body
    std::vector<double> b;
    b.reserve(pts.size());
    for (const auto& p : pts)
    {
        Eigen::Vector3f d = p - cam;
        const float len = d.norm();
        if (not (len > 0.0f)) continue;
        d /= len;
        // the ray against the body's bounding sphere: [t0, t1] is where a hit can be
        const Eigen::Vector3f oc = cam - c;
        const float bq = oc.dot(d), cq = oc.squaredNorm() - rad_t * rad_t, disc = bq * bq - cq;
        if (disc < 0.0f) continue;
        const float sq = std::sqrt(disc);
        float t = std::max(0.0f, -bq - sq);
        const float t1 = -bq + sq;
        bool hit = false;
        for (int it = 0; it < 128 and t <= t1; ++it)
        {
            const Eigen::Vector3f x = cam + t * d;
            const float s = rc::ai::parts::solid_sdf(x, th.cx, th.cy, th.H, th.w, th.h, th.yaw, T, span);   // TB1 r1: a region is not a surface
            if (s < 1e-4f) { hit = true; break; }   // the root finder's tolerance (0.1 mm), not a model cutoff
            t += s;
        }
        if (not hit) continue;
        const Eigen::Vector3f x = cam + t * d;
        if (x.z() < z_lo or x.z() > z_hi) continue;   // the same band as the observed statistic (rc::wall_seed)
        b.push_back(static_cast<double>((x.head<2>() - w.p).dot(w.n)));
    }
    out.n_hit = static_cast<int>(b.size());
    if (b.empty() or not (sigma_n > 0.0)) return out;
    const double inv = 1.0 / sigma_n, nb = static_cast<double>(b.size());
    const auto cdf = [&](double x) { double a = 0.0; for (const double v : b) a += 0.5 * std::erfc(-(x - v) * inv * M_SQRT1_2); return a / nb; };
    const auto pdf = [&](double x)
    { double a = 0.0; for (const double v : b) { const double z = (x - v) * inv; a += std::exp(-0.5 * z * z); } return a * inv / (nb * std::sqrt(2.0 * M_PI)); };
    const auto [lo_it, hi_it] = std::minmax_element(b.begin(), b.end());
    const auto quantile = [&](double q)
    {
        double lo = *lo_it - 8.0 * sigma_n, hi = *hi_it + 8.0 * sigma_n;
        for (int it = 0; it < 60; ++it) { const double m = 0.5 * (lo + hi); (cdf(m) < q ? lo : hi) = m; }
        return 0.5 * (lo + hi);
    };
    const double x5 = quantile(0.05), x95 = quantile(0.95);
    out.mid = 0.5 * (x5 + x95);
    const double n = static_cast<double>(std::max(1, n_obs)), f5 = pdf(x5), f95 = pdf(x95);
    out.var_stat = 0.25 * (0.05 * 0.95 / (n * f5 * f5) + 0.05 * 0.95 / (n * f95 * f95));
    out.ok = true;
    return out;
}

// ── WF1 (owner 12-06): WHICH wall is an attachment HYPOTHESIS, scored by the first view — not an argmin ─────────────────────────
// BASE took the wall nearest the banded cloud's centroid. A partial view's centroid is biased toward the viewer, so a front-only
// view of a bed from its doorway put its back on the DOOR wall, 0.11 m nearer than its real headboard wall, with the robot inside
// the box and zero across-wall variance (task-RC1-report A.4: a 1.98 m, 6.6 σ error). Here every edge k of the room's outline is a
// hypothesis "the class body stands with its back on wall k" (back at the class stand-off s̄, the class-mean body centred along the
// wall on the cloud's middle, as birth_footprint places it), and the first view scores it:
//     log L_k = log S_k(u) + log N(m_k − m̂_k; 0, V_k)     (−inf if the camera stands inside the body)
//   · m_k the cloud's middle across wall k, m̂_k the middle RENDERED along the view's own rays on the body (render_middle — the
//     visible surface only, so a partial view predicts a partial middle), V_k = its sampling variance + σ_wall² + the robot pose's
//     across-wall share + the depth's and the stand-off's ±1σ render responses (as placement_map_on_wall's V_w);
//   · S_k the share of the body's back face on the wall segment (ends soft by the corner σ, the attachment factor's face_support):
//     a stub carries a body beside it, not one beyond its end;
//   · the camera inside the hypothesised body is impossible (the body would occlude its own sensor) — a support fact, not a cutoff;
//   · (round 1, review I4; round 2, I-C) the middle is a mixture: the body's render (1 − π_c^n) or the whole cloud false returns
//     (π_c^n, π_c = Model.AI2ClutterFrac per point, n the banded points) uniform over the room's span along the normal; rays that
//     miss the body leave only the second;
//   · (round 1) the body inside the room: Σ_corners log Φ(d/σ_c), d each footprint corner's signed distance to the outline;
//   · (round 1) the rivals' yaw: their posterior mass per four-face mode (relative to the MAP seed) is returned as mode log odds.
// The walls' prior is uniform: P(wall k) ∝ its length L_k and the along density on it is 1/L_k, so the product is the same for
// every wall (the attachment mixture's own form, CountableBelief::attachment). The seed is the MAP wall; the hypotheses' spread
// is CARRIED, not dropped: the first update's position covariance gains Σ_k p_k (c_k − c̄)(c_k − c̄)ᵀ (moment-matched).
// No view or no outline ⇒ BASE's nearest wall.
// ⚠ NUMERICAL (not a model constant): each render traces at most kRenderRays of the observed rays (a fixed stride); the middle's
// sampling variance still uses every observed point (n_obs). 14 edges × 5 renders × 30 000 rays was seconds on the compute thread.
inline constexpr std::size_t kRenderRays = 2048;
inline std::optional<WallSeed> wall_seed_viewed(const std::vector<Eigen::Vector3f>& pts, float z_lo, float z_hi, const CountableConfig& cfg,
                                                const BirthView& view, const std::string& name)
{
    const auto& poly = view.room_polygon;
    std::vector<Eigen::Vector2f> xy;
    std::vector<Eigen::Vector3f> rays;
    int n_obs = 0;
    for (const auto& p : pts) if (p.z() >= z_lo and p.z() <= z_hi) { xy.emplace_back(p.x(), p.y()); ++n_obs; }
    if (xy.size() < 10) return std::nullopt;
    {
        const std::size_t stride = std::max<std::size_t>(1, (pts.size() + kRenderRays - 1) / kRenderRays);
        for (std::size_t i = 0; i < pts.size(); i += stride) rays.push_back(pts[i]);
    }
    Eigen::Vector2f c = Eigen::Vector2f::Zero();
    for (const auto& q : xy) c += q;
    c /= static_cast<float>(xy.size());
    const float prior_d = cfg.ai2_prior_depth_m > 0.0f ? cfg.ai2_prior_depth_m : cfg.ai2_prior_footprint_m;
    const float sd_d = cfg.ai2_prior_depth_std > 0.0f ? cfg.ai2_prior_depth_std : cfg.ai2_prior_footprint_std;
    const rc::countable::VerticalSpan span = cfg.birth_span();   // the birth: the class seeds the span
    BirthSolid solid;
    for (const auto& pr : cfg.shape_proportions) solid.q.push_back(0.5 * (double(pr.lo) + double(pr.hi)));
    const auto T = solid.table(cfg);
    const float s0 = cfg.wall_standoff_m, ss = cfg.wall_standoff_std_m;
    const float H_bar = cfg.ai2_prior_height_m;
    const double pi_c = std::clamp(double(cfg.ai2_clutter_frac), 1e-12, 1.0 - 1e-12);   // the clutter weight, a probability's domain
    const double sig_c = std::sqrt(double(CountableBeliefParams{}.model_sigma_m) * double(CountableBeliefParams{}.model_sigma_m)
                                   + double(kRoomCornerSigmaStandInM) * double(kRoomCornerSigmaStandInM));
    const auto norm_cdf_d = [](double z) { return 0.5 * std::erfc(-z * M_SQRT1_2); };
    // the room's extent along a wall's inward normal from its foot (CountableFitter::room_span's rule on this outline)
    const auto span_along = [&](const WallRef& w) -> double
    {
        double best = std::numeric_limits<double>::infinity();
        const std::size_t m = poly.size();
        for (std::size_t i = 0; i < m; ++i)
        {
            if (w.edge >= 0 and (i == std::size_t(w.edge) or i == (std::size_t(w.edge) + 1) % m or (i + 1) % m == std::size_t(w.edge))) continue;
            const Eigen::Vector2f a = poly[i], ab = poly[(i + 1) % m] - a;
            const float den = w.n.x() * ab.y() - w.n.y() * ab.x();
            if (den == 0.0f) continue;
            const Eigen::Vector2f ap = a - w.p;
            const float tt = (ap.x() * ab.y() - ap.y() * ab.x()) / den, uu = (ap.x() * w.n.y() - ap.y() * w.n.x()) / den;
            if (tt > 0.0f and uu >= 0.0f and uu <= 1.0f) best = std::min(best, double(tt));
        }
        return std::isfinite(best) ? best : 0.0;
    };
    struct Hyp { WallSeed ws; double logL = -std::numeric_limits<double>::infinity(); Eigen::Vector2f centre; };
    std::vector<Hyp> hyps;
    for (int k = 0; k < int(poly.size()); ++k)
    {
        const WallRef w = polygon_edge_wall(poly, k, edge_line_foot(poly, k, c), view.room_id);
        if (not w.ok) continue;
        const rc::BirthFootprint bf = rc::birth_footprint(xy, w.p, w.n, cfg.ai2_prior_footprint_m, prior_d, 0.0f);
        if (not bf.ok) continue;
        Hyp h;
        h.ws = WallSeed{bf, w, c};
        const Eigen::Vector2f n = w.n, t(-n.y(), n.x());
        const double along = (bf.centre - w.p).dot(t);
        const auto body = [&](float s, float hh)
        {
            const Eigen::Vector2f cc = w.p + t * float(along) + n * (s + 0.5f * hh);
            return CountableBeliefState{cc.x(), cc.y(), H_bar, bf.w, hh, bf.yaw};
        };
        const CountableBeliefState th = body(s0, bf.h);
        h.centre = Eigen::Vector2f(th.cx, th.cy);
        // the hypothesised body inside the room (review I4): the prior has no mass outside the outline. Each footprint corner's
        // signed distance to the outline is known to the corner's σ (the outline's corner stand-in and the body's model σ, the
        // containment's σ_c): log P(inside) = Σ_corners log Φ(d/σ_c) — a soft support, no cutoff
        double log_in = 0.0;
        for (const auto& k4 : rc::containment::corners(th.cx, th.cy, th.w, th.h, th.yaw))
        {
            const auto sd = rc::containment::signed_distance(k4.p, poly, false, {}, {});
            log_in += std::log(std::max(std::numeric_limits<double>::min(), norm_cdf_d(double(sd.d) / sig_c)));
        }
        // the camera inside the body: impossible (the body would occlude its own sensor)
        {
            const Eigen::Vector2f d = view.cam.head<2>() - h.centre;
            const float cy = std::cos(th.yaw), sy = std::sin(th.yaw);
            const float lx = cy * d.x() + sy * d.y(), ly = -sy * d.x() + cy * d.y();
            if (std::abs(lx) <= 0.5f * th.w and std::abs(ly) <= 0.5f * th.h) { hyps.push_back(h); continue; }
        }
        // the segment's support at the back centre's along coordinate (from the edge's first vertex)
        const Eigen::Vector2f e0 = poly[std::size_t(k)], e1 = poly[(std::size_t(k) + 1) % poly.size()];
        const Eigen::Vector2f back = h.centre - n * (0.5f * th.h);
        const double L = (e1 - e0).norm();
        const double logS = log_segment_support(double((back - e0).dot((e1 - e0) / float(L))), double(th.w), L, double(w.sigma_m));
        if (not std::isfinite(logS)) { hyps.push_back(h); continue; }
        const auto render = [&](const CountableBeliefState& b)
        { return render_middle(rays, view.cam, b, T, span, w, z_lo, z_hi, cfg.ai2_sigma_base_m, n_obs); };
        // WF1 round 2 (review I-C): the alternative "the whole cloud is false returns" under the per-point mixture's clutter model:
        // each of the n_obs banded points is a false return with probability π_c (Model.AI2ClutterFrac), independently as the per-
        // point mixture treats them, so the cloud is π_c^n (its middle then uniform over the room's span along the normal). Round 1
        // used π_c for the WHOLE cloud — a floor independent of n that let unrelated walls take mass from a well-fitting one.
        const double D = std::max(double(bf.h), span_along(w));
        const double l_clutter = double(n_obs) * std::log(pi_c) - std::log(D);
        const RenderedMiddle rw = render(th);
        // rays that miss the body (review I4): the hypothesis explains none of the observed points — every one is a false return, the
        // per-point mixture's clutter component (Model.AI2ClutterFrac), its across-wall middle uniform over the room's span
        if (not rw.ok) { h.logL = logS + log_in + l_clutter; hyps.push_back(h); continue; }
        double var_pose = 0.0;
        if (view.have_pose)
        {
            const Eigen::Vector2f lever = c - view.robot_xy;
            const Eigen::Vector3d g(n.x(), n.y(), double(n.dot(Eigen::Vector2f(-lever.y(), lever.x()))));
            var_pose = std::max(0.0, g.dot(view.sigma_pose * g));
        }
        double V = rw.var_stat + double(w.sigma_m) * double(w.sigma_m) + var_pose;
        const auto half = [](const RenderedMiddle& a, const RenderedMiddle& b) { return (a.ok and b.ok) ? 0.5 * (a.mid - b.mid) : 0.0; };
        const double dd = half(render(body(s0, bf.h + sd_d)), render(body(s0, bf.h - sd_d)));
        const double ds = ss > 0.0f ? half(render(body(s0 + ss, bf.h)), render(body(s0 - ss, bf.h))) : 0.0;
        V += dd * dd + ds * ds;
        // the middle under the hypothesis: the body's rendered middle, or (π_c) a false-return middle — the same mixture as above
        const double l_body = std::log1p(-std::exp(l_clutter + std::log(D))) + log_normal_1d(double(bf.mid_n) - rw.mid, V);
        const double hi = std::max(l_body, l_clutter);
        h.logL = logS + log_in + hi + std::log(std::exp(l_body - hi) + std::exp(l_clutter - hi));
        hyps.push_back(h);
    }
    double best = -std::numeric_limits<double>::infinity();
    std::size_t kb = hyps.size();
    for (std::size_t k = 0; k < hyps.size(); ++k) if (hyps[k].logL > best) { best = hyps[k].logL; kb = k; }
    if (kb == hyps.size())
    {
        std::print("[{}] birth wall hypotheses (view): none explains the first view ({} edges) → the nearest wall (BASE)\n", name,
                   poly.size());
        return std::nullopt;
    }
    double z = 0.0;
    for (const auto& h : hyps) if (std::isfinite(h.logL)) z += std::exp(h.logL - best);
    Eigen::Vector2d cbar = Eigen::Vector2d::Zero();
    std::vector<double> p(hyps.size(), 0.0);
    for (std::size_t k = 0; k < hyps.size(); ++k)
        if (std::isfinite(hyps[k].logL)) { p[k] = std::exp(hyps[k].logL - best) / z; cbar += p[k] * hyps[k].centre.cast<double>(); }
    Eigen::Matrix2d spread = Eigen::Matrix2d::Zero();
    for (std::size_t k = 0; k < hyps.size(); ++k)
        if (p[k] > 0.0) { const Eigen::Vector2d d = hyps[k].centre.cast<double>() - cbar; spread += p[k] * d * d.transpose(); }
    WallSeed out = hyps[kb].ws;
    out.bf.pos_cov += spread.cast<float>();
    out.map_p = float(p[kb]);
    {   // the rivals' YAW (review I4): a hypothesis on a perpendicular / opposite wall is the MAP body turned m·π/2 — the four-face mode
        // m relative to the seed. Their posterior mass is the first view's evidence on the modes, carried as log odds against the seed's
        // mode (the front evidence's own [−6, 6] range, CountableBelief::resolve_front_geometric's re-baseline).
        std::array<double, 4> pm{0.0, 0.0, 0.0, 0.0};
        for (std::size_t k = 0; k < hyps.size(); ++k)
        {
            if (not (p[k] > 0.0)) continue;
            const double dm = std::remainder(double(hyps[k].ws.bf.yaw) - double(out.bf.yaw), 2.0 * M_PI);
            const int m = int(((std::lround(dm / (0.5 * M_PI)) % 4) + 4) % 4);
            pm[std::size_t(m)] += p[k];
        }
        for (int m = 0; m < 4; ++m)
            out.mode_logodds(m) = pm[std::size_t(m)] > 0.0 ? float(std::clamp(std::log(pm[std::size_t(m)] / pm[0]), -6.0, 6.0)) : -6.0f;
        out.mode_logodds(0) = 0.0f;
    }
    std::string which;
    for (std::size_t k = 0; k < hyps.size(); ++k)
        if (p[k] > 1e-3) which += std::format(" e{}:{:.3f}", hyps[k].ws.w.edge, p[k]);
    std::print("[{}] birth wall hypotheses (view): MAP edge {} (p {:.3f}) of {}; p>1e-3:{}; hypothesis spread std ({:.3f}, {:.3f}); "
               "mode log odds ({:.2f}, {:.2f}, {:.2f}, {:.2f})\n", name, out.w.edge, p[kb], hyps.size(), which, std::sqrt(spread(0, 0)),
               std::sqrt(spread(1, 1)), out.mode_logodds(0), out.mode_logodds(1), out.mode_logodds(2), out.mode_logodds(3));
    return out;
}

// The wall seed the birth uses: the first view's MAP wall when the view and the outline are known (WF1), else BASE's nearest wall.
inline std::optional<WallSeed> choose_wall_seed(const std::vector<Eigen::Vector3f>& pts, float z_lo, float z_hi, const CountableConfig& cfg,
                                                const NearestWall& nearest_wall, const BirthView* view, const std::string& name)
{
    if (view and view->have_cam and view->room_polygon.size() >= 3)
        if (auto ws = wall_seed_viewed(pts, z_lo, z_hi, cfg, *view, name); ws) return ws;
    return wall_seed(pts, z_lo, z_hi, cfg, nearest_wall);
}

inline std::optional<Eigen::Matrix2f> birth_on_priors(CountableBeliefState& s0, const std::vector<Eigen::Vector3f>& pts, float z_lo,
                                                      float z_hi, const CountableConfig& cfg, const NearestWall& nearest_wall,
                                                      const std::string& name, const BirthView* view = nullptr,
                                                      Eigen::Vector4f* mode_logodds = nullptr)
{
    const auto ws = choose_wall_seed(pts, z_lo, z_hi, cfg, nearest_wall, view, name);
    if (not ws) return std::nullopt;
    apply_wall_seed(s0, *ws, name);
    if (mode_logodds) *mode_logodds = ws->mode_logodds;
    return ws->bf.pos_cov;
}

// log of the standard normal's mass over [a, b] (a < b), in the tail-safe form.
inline double log_mass(double a, double b)
{
    const double m = 0.5 * (std::erfc(-b * M_SQRT1_2) - std::erfc(-a * M_SQRT1_2));
    return m > 0.0 ? std::log(m) : -std::numeric_limits<double>::infinity();
}

// The placement mixture's MAP seed (final fix wave F2; view-conditional in CB1). A class whose manifest declares [prior.placement]
// (the chair: p_free 0.5, p_against_wall 0.5) is EITHER against its nearest wall OR free in the room. The seed is the hypothesis
// with the larger
//     p · L(cloud | wall)   vs   (1 − p) · L(cloud | free),
// both in the ONE coordinate the placement speaks about: across the wall (along it both seeds take the cloud's middle). The
// evidence is the cloud's middle m = (p5 + p95)/2 from the wall (rc::birth_footprint's mid_n).
//
// CB1 — WITH A FIRST VIEW (view.have_cam), the hypotheses PREDICT m by rendering the class solid along the first view's rays
// (render_middle), instead of comparing it with a fixed body centre:
//  · Wall: the class-mean body with its back at the declared stand-off s ([prior.attachment]), back face onto the wall, centred
//    along the wall on the cloud. m ~ N(m̂_w, V_w),
//      V_w = V_stat + Σ_j (Δ_j m̂_w)² + σ_wall² + gᵀ Σ_pose g,
//    Δ_j m̂_w = (m̂_w(+σ_j) − m̂_w(−σ_j))/2 the render's response to each class prior over ±1σ: the stand-off (s, σ_s:
//    [prior.attachment] standoff_m / standoff_std_m), the depth (h̄, Model.AI2PriorDepthStd), the width (w̄,
//    Model.AI2PriorFootprintStd), the height (H̄, Model.AI2PriorHeightStd) and each [[shape.proportion]] ((hi − lo)/√12); σ_wall the
//    room wall's own std (WallRef::sigma_m); g = (n, n·ẑ×(c − r)) the across-wall shift of the cloud per unit robot pose error
//    (x, y, ψ), c the cloud's centre, r the robot (the cloud is measured from the robot, the wall is the room's).
//  · Free: the class-mean body at the cloud seed renders the view's offset δ = m̂_f − c_f of the middle from the body centre; the
//    centre itself is uniform over the room's span along n, [h̄/2, D − h̄/2] — the free hypothesis's own placement prior. (BASE
//    centred that prior ON the cloud, x_f ± σ_pos, so the free hypothesis was scored with the data it was meant to predict and
//    always sat at its peak.) Marginalising the centre: L_free = [Φ((b − ĉ)/σ_f) − Φ((a − ĉ)/σ_f)]/(b − a), ĉ = m − δ,
//    σ_f² = V_stat + Σ_j (Δ_j m̂_f)² (depth, width, height, proportions) + gᵀ Σ_pose g. D unknown ⇒ BASE's free term.
// No constant is new: every σ is a declared class prior, the engine's camera σ, the wall's σ or the localiser's covariance.
// WITHOUT a view (no camera pose): BASE's comparison, unchanged — a fixed wall centre x_w = s + h̄/2 and the cloud-seeded free term.
inline bool placement_map_on_wall(const WallSeed& ws, const CountableBeliefState& free_seed, const CountableConfig& cfg, float p,
                                  const std::string& name, const std::vector<Eigen::Vector3f>* pts = nullptr, float z_lo = 0.0f,
                                  float z_hi = 0.0f, const BirthView* view = nullptr, float* p_wall = nullptr)
{
    // the placement POSTERIOR P(against the wall | first view) = 1 / (1 + e^(lf − lw)): reported (log, tests, the replay tool); it
    // decides the placement only — the yaw-mode prior uses the CLASS p_against_wall (fix round 1, owner ruling I3)
    const auto post = [p_wall](double lw, double lf)
    {   // review M6: two degenerate log-densities (−inf − −inf) give no posterior; p_wall is then left untouched
        const double q = 1.0 / (1.0 + std::exp(lf - lw));
        if (p_wall and std::isfinite(q)) *p_wall = static_cast<float>(q);
    };
    const float h_bar = ws.bf.h;
    const double m = ws.bf.mid_n;
    if (view and view->have_cam and pts)
    {
        const rc::countable::VerticalSpan span = cfg.birth_span();   // the birth: the class seeds the span
        const Eigen::Vector2f n = ws.w.n, t(-n.y(), n.x());
        const float w_bar = ws.bf.w;
        const float H_bar = cfg.ai2_prior_height_m;
        const float sd_d = cfg.ai2_prior_depth_std > 0.0f ? cfg.ai2_prior_depth_std : cfg.ai2_prior_footprint_std;
        BirthSolid solid;
        std::vector<double> q_sd;
        for (const auto& pr : cfg.shape_proportions)
        { solid.q.push_back(0.5 * (double(pr.lo) + double(pr.hi))); q_sd.push_back((double(pr.hi) - double(pr.lo)) / std::sqrt(12.0)); }
        int n_obs = 0;
        for (const auto& q : *pts) if (q.z() >= z_lo and q.z() <= z_hi) ++n_obs;
        const double sig_n = cfg.ai2_sigma_base_m;
        const double along = (ws.bf.centre - ws.w.p).dot(t);   // the cloud's middle along the wall (both hypotheses)
        // the bodies: (s, w, h, H) for the wall one (back at s, centre s + h/2 in), (w, h, H) at the cloud seed for the free one
        const auto wall_body = [&](float s, float w_, float h_, float H_)
        {
            const Eigen::Vector2f cc = ws.w.p + t * float(along) + n * (s + 0.5f * h_);
            return CountableBeliefState{cc.x(), cc.y(), H_, w_, h_, ws.bf.yaw};
        };
        const auto free_body = [&](float w_, float h_, float H_)
        { return CountableBeliefState{free_seed.cx, free_seed.cy, H_, w_, h_, free_seed.yaw}; };
        const auto render = [&](const CountableBeliefState& th, const BirthSolid& so)
        { return render_middle(*pts, view->cam, th, so.table(cfg), span, ws.w, z_lo, z_hi, sig_n, n_obs); };
        // Δ over ±1σ of one prior: the half-difference of the two renders (0 if either side sees nothing)
        const auto half_diff = [](const RenderedMiddle& a, const RenderedMiddle& b) { return (a.ok and b.ok) ? 0.5 * (a.mid - b.mid) : 0.0; };
        double var_pose = 0.0;
        if (view->have_pose)
        {
            const Eigen::Vector2f lever = ws.c - view->robot_xy;
            const Eigen::Vector3d g(n.x(), n.y(), double(n.dot(Eigen::Vector2f(-lever.y(), lever.x()))));
            var_pose = std::max(0.0, g.dot(view->sigma_pose * g));
        }
        const float s0 = cfg.wall_standoff_m, ss = cfg.wall_standoff_std_m;
        const RenderedMiddle rw = render(wall_body(s0, w_bar, h_bar, H_bar), solid);
        const RenderedMiddle rf = render(free_body(w_bar, h_bar, H_bar), solid);
        if (rw.ok and rf.ok)
        {
            double vw = rw.var_stat + double(ws.w.sigma_m) * double(ws.w.sigma_m) + var_pose;
            double vf = rf.var_stat + var_pose;
            const auto add = [](double& v, double d) { v += d * d; };
            add(vw, half_diff(render(wall_body(s0 + ss, w_bar, h_bar, H_bar), solid), render(wall_body(s0 - ss, w_bar, h_bar, H_bar), solid)));
            add(vw, half_diff(render(wall_body(s0, w_bar, h_bar + sd_d, H_bar), solid), render(wall_body(s0, w_bar, h_bar - sd_d, H_bar), solid)));
            add(vf, half_diff(render(free_body(w_bar, h_bar + sd_d, H_bar), solid), render(free_body(w_bar, h_bar - sd_d, H_bar), solid)));
            const float sw = cfg.ai2_prior_footprint_std, sH = cfg.ai2_prior_height_std;
            add(vw, half_diff(render(wall_body(s0, w_bar + sw, h_bar, H_bar), solid), render(wall_body(s0, w_bar - sw, h_bar, H_bar), solid)));
            add(vf, half_diff(render(free_body(w_bar + sw, h_bar, H_bar), solid), render(free_body(w_bar - sw, h_bar, H_bar), solid)));
            add(vw, half_diff(render(wall_body(s0, w_bar, h_bar, H_bar + sH), solid), render(wall_body(s0, w_bar, h_bar, H_bar - sH), solid)));
            add(vf, half_diff(render(free_body(w_bar, h_bar, H_bar + sH), solid), render(free_body(w_bar, h_bar, H_bar - sH), solid)));
            for (std::size_t k = 0; k < solid.q.size(); ++k)
            {
                BirthSolid up = solid, dn = solid;
                up.q[k] += q_sd[k]; dn.q[k] -= q_sd[k];
                add(vw, half_diff(render(wall_body(s0, w_bar, h_bar, H_bar), up), render(wall_body(s0, w_bar, h_bar, H_bar), dn)));
                add(vf, half_diff(render(free_body(w_bar, h_bar, H_bar), up), render(free_body(w_bar, h_bar, H_bar), dn)));
            }
            const double lw = std::log(static_cast<double>(p)) + log_normal_1d(m - rw.mid, vw);
            const double cf = (Eigen::Vector2f(free_seed.cx, free_seed.cy) - ws.w.p).dot(n);
            const double delta = rf.mid - cf, c_hat = m - delta, sf = std::sqrt(vf);
            const double D = view->room_span ? double(view->room_span(ws.w)) : 0.0, a = 0.5 * h_bar, b = D - 0.5 * h_bar;
            if (b > a and sf > 0.0)
            {
                const double lf = std::log(1.0 - static_cast<double>(p)) + log_mass((a - c_hat) / sf, (b - c_hat) / sf) - std::log(b - a);
                const bool wall = lw > lf;
                post(lw, lf);
                std::print("[{}] birth placement MAP (view): p(wall) {:.2f}; cloud middle {:.3f} m off the wall ({} pts, cam {:.2f} m off "
                           "the wall, {:.2f} m away); wall render {:.3f} ± {:.3f} ({} hits) → log {:.2f}; free render offset {:+.3f}, "
                           "centre {:.3f} ± {:.3f} over [{:.2f}, {:.2f}] (uniform over the room span) → log {:.2f}; pose σ across {:.3f} → {}\n",
                           name, p, m, n_obs, (view->cam.head<2>() - ws.w.p).dot(n), (view->cam.head<2>() - ws.c).norm(), rw.mid,
                           std::sqrt(vw), rw.n_hit, lw, delta, c_hat, sf, a, b, lf, std::sqrt(var_pose),
                           wall ? "AGAINST THE WALL" : "FREE (cloud seed)");
                return wall;
            }
            // fix round 1 (review M4): the room's span is unknown ⇒ BASE's comparison for BOTH terms (a rendered wall term against
            // BASE's cloud-centred free term would mix the two models)
            std::print("[{}] birth placement MAP (view): the room span along the wall normal is unknown ({:.2f} m) → BASE's comparison\n",
                       name, D);
        }
        else
            std::print("[{}] birth placement MAP (view): a hypothesis rendered no hit (wall {}, free {}) → BASE's comparison\n", name,
                       rw.n_hit, rf.n_hit);
    }
    const double e = static_cast<double>(h_bar) - ws.bf.extent_n;
    const double v_obs = e * e / 12.0;
    const double x_w = cfg.wall_standoff_m + 0.5 * h_bar;
    const double x_f = (Eigen::Vector2f(free_seed.cx, free_seed.cy) - ws.w.p).dot(ws.w.n);
    const double sp = CountableBeliefParams{}.prior_pos_std;
    const double ss = cfg.wall_standoff_std_m;
    const double lw = std::log(static_cast<double>(p))        + log_normal_1d(m - x_w, v_obs + ss * ss);
    const double lf = std::log(1.0 - static_cast<double>(p))  + log_normal_1d(m - x_f, v_obs + sp * sp);
    const bool wall = lw > lf;
    post(lw, lf);
    std::print("[{}] birth placement MAP: p(wall) {:.2f}; cloud middle {:.3f} m off the wall (extent {:.3f}, class depth {:.3f}); "
               "wall seed {:.3f} ± {:.3f} → log {:.2f}; free seed {:.3f} ± {:.3f} → log {:.2f} → {}\n",
               name, p, m, ws.bf.extent_n, h_bar, x_w, std::sqrt(v_obs + ss * ss), lw, x_f, std::sqrt(v_obs + sp * sp), lf,
               wall ? "AGAINST THE WALL" : "FREE (cloud seed)");
    return wall;
}

// ── XP1 (owner 2026-12-09): the flush prior as a MIXTURE over the cloud's distance to the wall ─────────────────────────────────
// A class that declares a wall-flush prior π = WallFlushPrior (bed 0.9, nightstand 0.9, toilet 0.95) and no [prior.placement] is
// EITHER flush against the seed's wall OR free-standing in the room, and the first view's banded cloud says which, through the one
// coordinate the flush prior speaks about: across the wall (b = distance along the wall's inward normal n). The cloud enters as two
// statistics, its NEAR end m_lo = p5(b) (the cloud's distance to the wall) and its FAR end m_hi = p95(b) (its reach into the room) —
// the percentiles CB1's middle is made of. Each carries σ² = σ_n² + σ_cm²: the engine's on-surface σ (Model.AI2SigmaBaseM) and the
// frame's COMMON-MODE position error (Model.AI2CommonModePosStd), which every return of one mask shares — so 47 000 returns do not
// pin an end to σ_n/√N (the correlated-points rule; the per-point product was tried and its posterior was numerically singular).
//   · Flush: the body is the slab [s, s + h] — s the back's stand-off ([prior.attachment] s̄ ± σ_s, widened by the shifts of the whole
//     cloud against the wall: the wall's own σ and the robot pose's across-wall share, as placement_map_on_wall's V_w), h the class
//     depth (Model.AI2PriorDepthM ± AI2PriorDepthStd, else the footprint's). The far end is the face toward the room:
//     m_hi ~ N(s̄ + h̄, σ_s'² + σ_h² + σ²). The near end lies somewhere between the back and the face (how much of the top or the sides
//     the view showed is unknown — uniform): p(m_lo | m_hi) = Φ((m_lo − s̄)/√(σ_s'² + σ²)) / (m_hi − s̄).
//   · Free: the same body anywhere in the room's span D along n (the free hypothesis's own placement prior, as CB1's): one end
//     uniform over the span, p = Φ(m_lo/σ) Φ((D − m_hi)/σ) / (D − h̄), and the cloud inside one body depth:
//     p(m_hi − m_lo) = Φ((h̄ − (m_hi − m_lo))/√(σ_h² + 2σ²)) / h̄ (either orientation: no camera side is assumed).
// The seed is the MAP; the posterior P(flush | cloud) is reported. A cloud far from every wall keeps its cloud seed; one touching the
// wall still goes flush — the class prior is a weight, not a snap. Every σ and weight is a declared class prior, the engine's, the
// wall's or the localiser's; p5/p95 are CB1's. ⚠ APPROXIMATION (flagged): the near end's correlation with the far end through s is
// dropped, and the far end is taken as the room-side face (a top-only view of a deep body reaches less far: it then reads as a
// slightly shallower body, within σ_h).
struct CloudPlacement { bool ok = false; double lw = -std::numeric_limits<double>::infinity(), lf = -std::numeric_limits<double>::infinity();
                        double m_lo = 0.0, m_hi = 0.0; };
inline CloudPlacement cloud_distance_placement(const WallSeed& ws, const CountableConfig& cfg, float p, const std::vector<Eigen::Vector3f>& pts,
                                               float z_lo, float z_hi, double D, double var_common)
{
    CloudPlacement out;
    std::vector<double> b;
    for (const auto& q : pts)
        if (q.z() >= z_lo and q.z() <= z_hi) b.push_back(double((q.head<2>() - ws.w.p).dot(ws.w.n)));
    const double h_bar = cfg.ai2_prior_depth_m > 0.0f ? cfg.ai2_prior_depth_m : cfg.ai2_prior_footprint_m;
    const double sd_h = cfg.ai2_prior_depth_std > 0.0f ? cfg.ai2_prior_depth_std : cfg.ai2_prior_footprint_std;
    const double var_e = double(cfg.ai2_sigma_base_m) * double(cfg.ai2_sigma_base_m)
                       + double(cfg.ai2_common_mode_pos_std) * double(cfg.ai2_common_mode_pos_std);
    if (b.empty() or not (D > h_bar) or not (h_bar > 0.0) or not (var_e > 0.0)) return out;
    std::ranges::sort(b);
    const auto pct = [&](double q) { return b[std::size_t(std::lround(q * double(b.size() - 1)))]; };
    const double m_lo = pct(0.05), m_hi = pct(0.95), se = std::sqrt(var_e);
    out.m_lo = m_lo; out.m_hi = m_hi;
    const auto log_Phi = [](double z) { return std::log(std::max(std::numeric_limits<double>::min(), 0.5 * std::erfc(-z * M_SQRT1_2))); };
    const double var_s = double(cfg.wall_standoff_std_m) * double(cfg.wall_standoff_std_m) + std::max(0.0, var_common);
    const double s_bar = cfg.wall_standoff_m;
    // flush
    double lw = log_normal_1d(m_hi - (s_bar + h_bar), var_s + sd_h * sd_h + var_e);
    lw += log_Phi((m_lo - s_bar) / std::sqrt(var_s + var_e)) - std::log(std::max(m_hi - s_bar, se));
    // free
    double lf = log_Phi(m_lo / se) + log_Phi((D - m_hi) / se) - std::log(D - h_bar);
    lf += log_Phi((h_bar - (m_hi - m_lo)) / std::sqrt(sd_h * sd_h + 2.0 * var_e)) - std::log(h_bar);
    out.lw = std::log(double(p)) + lw;
    out.lf = std::log(1.0 - double(p)) + lf;
    out.ok = std::isfinite(out.lw) or std::isfinite(out.lf);
    return out;
}

// The birth's seed: s0 arrives as the cold-start footprint (the cloud's moment centre and extents, the fitter's); for a class
// that declares a back-face attachment, and when room geometry is known, the seed is the PLACEMENT MIXTURE's MAP: {against its
// wall, free in the room}, each hypothesis scored by the likelihood of the cloud's distance to the wall (cloud_distance_placement;
// the chair, which declares [prior.placement], keeps its CB1 render comparison, placement_map_on_wall, as does any class while the
// room's span is unknown), weighted by the class's P(against a wall) π. π is the ONE number the belief's attachment factor uses
// (CountableBelief::attachment): [prior.placement] p_against_wall when declared (the chair), else WallFlushPrior
// ([prior.attachment] class_prior / flush_prior: bed 0.9, nightstand 0.9, toilet 0.95, hood 1, refrigerator 0).
// XP1 (owner 2026-12-09): before, a class without [prior.placement] took p = 1 implied — the back SNAPPED onto the nearest wall
// whatever the cloud said, so a 0.97 × 0.30 m 'bed' cloud 2.5 m off the wall (tour1 bed_28, a mislabelled armchair) was born
// 1.4 m away from its own data. Now the class prior is a weight, not a snap: a cloud far from every wall keeps its cloud seed,
// one at the wall still goes flush. HB1: the hood (declared 0.98) is that mixture too — it has no π = 1 short-cut; π = 0 (the
// refrigerator) is never wall-seeded, as its attachment factor never attaches it. Never a c2v class (rc::birth_on_wall).
// Returns the cloud's EXCESS position covariance when the wall placed the seed, nullopt when s0 is left as it came. p_wall (CB1),
// when given, receives the placement mixture's POSTERIOR P(against the wall | first view); it is left untouched when no mixture
// decided (no room geometry, too few points).
inline float placement_prior(const CountableConfig& cfg)
{
    return std::clamp(cfg.placement_p_against_wall.value_or(cfg.ai2_wall_flush_prior), 0.0f, 1.0f);
}
// The class as countable_wall_mount.h reads it: mounted only when its card says it hangs AND attaches to a wall.
inline WallMount wall_mount(const CountableConfig& cfg)
{
    if (not (cfg.birth_span().hangs() and birth_on_wall(cfg))) return {};
    const bool own = cfg.ai2_prior_depth_m > 0.0f;
    return {placement_prior(cfg), own ? cfg.ai2_prior_depth_m : cfg.ai2_prior_footprint_m, own ? cfg.ai2_prior_depth_std : cfg.ai2_prior_footprint_std,
            cfg.wall_standoff_m, cfg.ai2_common_mode_pos_std, kRoomCornerSigmaStandInM};
}
inline std::optional<Eigen::Matrix2f> seed_birth(CountableBeliefState& s0, const std::vector<Eigen::Vector3f>& pts, float z_lo,
                                                 float z_hi, const CountableConfig& cfg, bool have_room_geometry,
                                                 const NearestWall& nearest_wall, const std::string& name,
                                                 const BirthView* view = nullptr, float* p_wall = nullptr,
                                                 Eigen::Vector4f* mode_logodds = nullptr)
{
    if (not (have_room_geometry and birth_on_wall(cfg))) return std::nullopt;
    const float p = placement_prior(cfg);
    // HB1 (review 2026-12-10, 4.1): NO p >= 1 short-cut. A prior of exactly 1 deletes the free hypothesis from the model, and the
    // mixture below then cannot weigh the cloud against it — a hood cloud on no wall was born at the wall-prior MAP, 2.27 m from its
    // own data (tour5 hood_30/31). A class's wall prior is a number < 1 (the hood declares 0.98); a degenerate declared 1 still runs
    // the mixture, but its free term is -inf, so it is the manifest that must say how often the class is NOT against a wall.
    if (p <= 0.0f) return std::nullopt;                                                                         // flush weight 0: the cloud seed
    const auto ws = choose_wall_seed(pts, z_lo, z_hi, cfg, nearest_wall, view, name);
    if (not ws) return std::nullopt;
    bool wall = false;
    const double D = (view and view->room_span) ? double(view->room_span(ws->w)) : 0.0;
    const CloudPlacement cp = cfg.placement_p_against_wall ? CloudPlacement{}   // the chair: its own placement mixture (CB1), below
                            : cloud_distance_placement(*ws, cfg, p, pts, z_lo, z_hi, D, [&] {
                                  double v = double(ws->w.sigma_m) * double(ws->w.sigma_m);
                                  if (view and view->have_pose)
                                  {
                                      const Eigen::Vector2f n = ws->w.n, lever = ws->c - view->robot_xy;
                                      const Eigen::Vector3d g(n.x(), n.y(), double(n.dot(Eigen::Vector2f(-lever.y(), lever.x()))));
                                      v += std::max(0.0, g.dot(view->sigma_pose * g));
                                  }
                                  return v; }());
    if (cp.ok)
    {
        wall = cp.lw > cp.lf;
        const double q = 1.0 / (1.0 + std::exp(cp.lf - cp.lw));
        if (p_wall and std::isfinite(q)) *p_wall = float(q);
        std::print("[{}] birth placement (cloud distance, XP1): cloud from {:.3f} to {:.3f} m off the wall (p5..p95); P(against the wall) "
                   "prior {:.2f} → posterior {:.3g} (log {:.2f} vs free {:.2f}, room span {:.2f} m) → {}\n", name, cp.m_lo, cp.m_hi, p, q,
                   cp.lw, cp.lf, D, wall ? "AGAINST THE WALL" : "FREE (cloud seed)");
    }
    else   // the chair's declared mixture, or the room's span unknown: the render / BASE comparison (placement_map_on_wall)
        wall = placement_map_on_wall(*ws, s0, cfg, p, name, &pts, z_lo, z_hi, view, p_wall);
    if (not wall) return std::nullopt;
    apply_wall_seed(s0, *ws, name);
    if (mode_logodds) *mode_logodds = ws->mode_logodds;
    return ws->bf.pos_cov;
}

}  // namespace rc
