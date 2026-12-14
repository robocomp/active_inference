// object_confusion.h — ★A DOOR MASK ON A MODELLED OBJECT IS EXPLAINED BY THAT OBJECT (2026-12-13, door_22; owner ruling 12-13).
// Header-only, DSR-free: the objects are the cycle's foreign claims (DoorCore::claims_, rc::exclusion::Claim — the same set the
// birth filter and the fit's point exclusion read).
//
// door_22 was born in 9 of 9 tours on the front of FRIDGE_0: the ZED's door detector labels a refrigerator front "door" now and then,
// and the legacy likelihood had only two causes for a mask at a place — the door, or an independent false alarm at f = 0.02. A MODELLED
// object standing in front of the place is a third cause the generative model knows about. Per camera and frame, with o the share of the
// place's aperture that object hides from this camera (line of sight, below) and p_k = P(the detector labels an object of class k "door"
// | it is in view):
//   under a door D:  the door reports only through its visible share, q' = q (1 − o)  (occlusion HOLDS: a hidden door is no trial);
//                    false alarms pass the same front end, f' = f_eff(q');
//                    and the object reports a door at the place at rate c = Σ_samples p_k(s) / N  (s hidden by k);
//   under nothing N: f' and the same c.
//   P(mask | D) = q' ⊕ c,  P(mask | N) = f' ⊕ c   (a ⊕ b = a + b − ab: either cause reports)
// so a hit is worth ln[(q' ⊕ c) / (f' ⊕ c)] — 0 when the object hides the whole place (o = 1: both sides are c) — and a miss
// ln[(1 − q') / (1 − f')] (c cancels: a frame without a mask says nothing about the object). With no object on the sightlines o = c = 0
// and both are TODAY's terms exactly (ViewLedger::add_bernoulli keeps the old arithmetic then).
// Explaining-away, not a gate: the hit is still a hit; its likelihood ratio has one more cause in both hypotheses.
//
// p_k: ONE GENERIC BETA PRIOR PER CLASS (owner 12-13: owner-style generic, never measured on graded objects). One frame is one Bernoulli
// trial, whose marginal under p ~ Beta(a, b) is its mean a / (a + b) exactly, so the ledger's per-frame form needs only the mean.
//   · a class whose front is a door-sized panel with hinges and a handle (refrigerator, wardrobe, closet, cabinet, cupboard, kitchen run,
//     dresser, bookcase, shelf): Beta(1, 1) — no knowledge of how often such a front is labelled "door", anything from never to always;
//   · every other class (chair, table, bed, toilet, nightstand, a generated class, …): Beta(1, 9) — rarely, held weakly (ten pseudo-trials).
//   ★ Both are GENERIC, OWNER-APPROVED 12-13, NEVER MEASURED ON GRADED OBJECTS.
// ⚑ Both are PRIORS, not fits; nothing was measured. The class is the node's name without its "_<n>" serial.
//
// o, c: the aperture rectangle (the published aperture: the wall line, floor to lintel) sampled on a kGrid × kGrid lattice of cell
// centres; a sample is hidden by the NEAREST claim box its segment from the camera crosses (an oriented footprint extruded over its
// height band; an unknown band spans every height — claims.h's own rule). No range cutoff, no overlap threshold.
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include "../door_geometry.h"
#include "../../../common/exclusion/claims.h"

namespace rc::door::core
{
struct ConfusionPrior
{
    float a = 1.0f, b = 9.0f;
    [[nodiscard]] float mean() const { return a / (a + b); }
};

/// The class of a node: its name without a trailing "_<digits>" serial ("refrigerator_26" -> "refrigerator").
[[nodiscard]] inline std::string_view object_class(std::string_view node)
{
    const auto us = node.rfind('_');
    if (us == std::string_view::npos or us + 1 >= node.size()) return node;
    const auto tail = node.substr(us + 1);
    return std::ranges::all_of(tail, [](char ch) { return std::isdigit(static_cast<unsigned char>(ch)) != 0; }) ? node.substr(0, us) : node;
}

/// The generic prior of P(the door detector labels an object of this class "door" | it is in view). See the header.
[[nodiscard]] inline ConfusionPrior confusion_prior(std::string_view cls)
{
    static constexpr std::array<std::string_view, 12> kPanelFronts{
        "refrigerator", "fridge", "wardrobe", "closet", "cabinet", "cupboard", "kitchen", "dresser", "bookcase", "bookshelf", "shelf", "shelving"};
    for (const auto p : kPanelFronts)
        if (cls.starts_with(p)) return {1.0f, 1.0f};
    return {1.0f, 9.0f};
}

/// A class whose front is a door-sized panel (the Beta(1, 1) list above). ★Fix 2 (owner 12-13): retina masks of such a class on a door's
/// predicted pixels are a confusing cause even with no node in the graph. Of retina's emitted labels (retina/etc/config.toml
/// Yolo.accepted_labels, Semantic.accepted_labels) these are: refrigerator, cabinet, bookshelf, shelf, kitchen island (by "kitchen").
[[nodiscard]] inline bool is_panel_front(std::string_view cls) { const auto p = confusion_prior(cls); return p.a == 1.0f and p.b == 1.0f; }

/// What the modelled objects do to one camera's view of one place: `hidden` = o, the share of the aperture's samples some object hides;
/// `confusion` = c, the rate at which those objects report a door at the place (Σ over hidden samples of the hiding object's prior mean / N).
struct ObjectCover { float hidden = 0.0f, confusion = 0.0f; };

/// The entry parameter of the segment p0 → p1 (t ∈ [0, 1]) into a claim's box, or +inf when it does not cross it. A segment that ENDS
/// inside the box (the box stands over the sample, e.g. against the wall) crosses it.
[[nodiscard]] inline double segment_box_entry(const Eigen::Vector3d& p0, const Eigen::Vector3d& p1, const rc::exclusion::Claim& c)
{
    const double cy = std::cos(double(c.fp.yaw)), sy = std::sin(double(c.fp.yaw));
    const auto local = [&](const Eigen::Vector3d& p) {
        const double dx = p.x() - c.fp.cx, dy = p.y() - c.fp.cy;
        return Eigen::Vector3d(cy * dx + sy * dy, -sy * dx + cy * dy, p.z());
    };
    const Eigen::Vector3d a = local(p0), d = local(p1) - a;
    constexpr double inf = std::numeric_limits<double>::infinity();
    const std::array<double, 3> lo{-0.5 * c.fp.w, -0.5 * c.fp.h, c.has_z() ? double(c.z0) : -inf};
    const std::array<double, 3> hi{0.5 * c.fp.w, 0.5 * c.fp.h, c.has_z() ? double(c.z1) : inf};
    // a camera INSIDE a solid is a box the model has wrong there (a camera cannot stand in furniture): it hides nothing from it
    if (a(0) >= lo[0] and a(0) <= hi[0] and a(1) >= lo[1] and a(1) <= hi[1] and a(2) >= lo[2] and a(2) <= hi[2]) return inf;
    double t0 = 0.0, t1 = 1.0;
    for (int i = 0; i < 3; ++i)
    {
        if (std::abs(d(i)) < 1e-12)
        {
            if (a(i) < lo[i] or a(i) > hi[i]) return inf;
            continue;
        }
        double ta = (lo[i] - a(i)) / d(i), tb = (hi[i] - a(i)) / d(i);
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
        if (t0 > t1) return inf;
    }
    return t0;
}

/// The covariance of a claim's position RELATIVE to the place (m², room frame): the claim's own (its producer's rt_covariance) plus the
/// place's along-wall sd on its wall direction (moving the place and its cameras by δ is moving the claim by −δ).
[[nodiscard]] inline Eigen::Matrix2d relative_cov(const rc::exclusion::Claim& c, const Eigen::Vector2f& wall_u, float along_sd)
{
    Eigen::Matrix2d S;
    S << double(c.cov_xx), double(c.cov_xy), double(c.cov_xy), double(c.cov_yy);
    if (not S.allFinite()) S.setZero();
    const Eigen::Vector2d u = wall_u.cast<double>();
    const double v = std::isfinite(along_sd) ? double(along_sd) * double(along_sd) : 0.0;
    return S + v * u * u.transpose();
}

/// P(the claim exists) as a probability (a NaN or out-of-range value is the hard footprint, 1: OX1's no-belief rule, viewpoint_score.h).
[[nodiscard]] inline double claim_p_exists(const rc::exclusion::Claim& c)
{
    return std::isfinite(c.p_exists) and c.p_exists >= 0.0f and c.p_exists <= 1.0f ? double(c.p_exists) : 1.0;
}

/// ★THE SEPARATING-AXIS SIGNED GAP between two convex plan shapes, each given by its points' projections on a set of axes: s > 0 apart
/// by at least s along the returned axis, s ≤ 0 overlapping (−s the least penetration over the axes). Exact as an intersection test
/// (s ≤ 0 ⇔ they meet, for convex shapes and the shapes' own edge normals); as a distance it is the linearisation the position
/// posterior is integrated through below.
struct SignedGap { double s = std::numeric_limits<double>::infinity(); Eigen::Vector2d n = Eigen::Vector2d::UnitX(); };

namespace detail
{
/// The interval of a rectangle (centre, half extents along ex / ey) on axis n.
inline std::pair<double, double> rect_on(const Eigen::Vector2d& c, const Eigen::Vector2d& ex, const Eigen::Vector2d& ey, double hx, double hy,
                                         const Eigen::Vector2d& n)
{
    const double m = c.dot(n), r = hx * std::abs(ex.dot(n)) + hy * std::abs(ey.dot(n));
    return {m - r, m + r};
}
inline void gap_on(SignedGap& g, bool& first, const std::pair<double, double>& A, const std::pair<double, double>& B, const Eigen::Vector2d& n)
{
    const double gap = std::max(A.first - B.second, B.first - A.second);
    if (first or gap > g.s) { g.s = gap; g.n = n; first = false; }
}
/// The claim's footprint as centre + axes + half extents.
struct Rect { Eigen::Vector2d c, ex, ey; double hx, hy; };
inline Rect rect_of(const rc::exclusion::Claim& k)
{
    const double cy = std::cos(double(k.fp.yaw)), sy = std::sin(double(k.fp.yaw));
    return {{double(k.fp.cx), double(k.fp.cy)}, {cy, sy}, {-sy, cy}, 0.5 * double(k.fp.w), 0.5 * double(k.fp.h)};
}
/// Gap between a plan segment [a, b] and a rectangle.
inline SignedGap seg_rect_gap(const Eigen::Vector2d& a, const Eigen::Vector2d& b, const Rect& r)
{
    SignedGap g; bool first = true;
    const auto seg_on = [&](const Eigen::Vector2d& n) { const double p = a.dot(n), q = b.dot(n); return std::pair{std::min(p, q), std::max(p, q)}; };
    for (const Eigen::Vector2d& n : {r.ex, r.ey}) gap_on(g, first, seg_on(n), rect_on(r.c, r.ex, r.ey, r.hx, r.hy, n), n);
    if (const Eigen::Vector2d d = b - a; d.norm() > 1e-12)
    {
        const Eigen::Vector2d n(-d.y() / d.norm(), d.x() / d.norm());
        gap_on(g, first, seg_on(n), rect_on(r.c, r.ex, r.ey, r.hx, r.hy, n), n);
    }
    return g;
}
/// Gap between two rectangles.
inline SignedGap rect_rect_gap(const Rect& p, const Rect& q)
{
    SignedGap g; bool first = true;
    for (const Eigen::Vector2d& n : {p.ex, p.ey, q.ex, q.ey})
        gap_on(g, first, rect_on(p.c, p.ex, p.ey, p.hx, p.hy, n), rect_on(q.c, q.ex, q.ey, q.hx, q.hy, n), n);
    return g;
}
/// ★P(the two shapes meet | the claim's position posterior): the Gaussian mass on the meeting side of the separating axis,
/// Φ(−s / σ_n), σ_n² = nᵀ Σ n the posterior's variance along that axis. σ_n = 0 (an exact pose): the step, met ⇔ s ≤ 0 (`closed`) or
/// s < 0 (an open volume: touching is not occupying it).
inline double p_meet(const SignedGap& g, const Eigen::Matrix2d& S, bool closed)
{
    const double v = g.n.dot(S * g.n);
    if (not (v > 0.0)) return closed ? (g.s <= 0.0 ? 1.0 : 0.0) : (g.s < 0.0 ? 1.0 : 0.0);
    return 0.5 * std::erfc(g.s / std::sqrt(2.0 * v));
}
}  // namespace detail

/// o and c for the camera at `cam` (room frame) looking at the aperture `ap`. Empty `objects` -> {0, 0}.
/// ★THE COVER IS AN EXPECTATION OVER WHERE THE OBJECTS ARE (owner 2026-12-14, tourDY door_25). A sample is hidden by claim k with
///  P_k = P(k exists) · P(k's box meets the sightline | k's position posterior and the place's along-wall sd `along_sd`): the 3-D question
///  (the box over its height band) is the plan one on the stretch of the sightline inside the band, and the plan one is the separating-axis
///  gap integrated through the relative position covariance (detail::p_meet). Claims are independent: P(hidden) = 1 − Π(1 − P_k), and the
///  confusion rate is the class prior of the nearest claim that hides it, c = Σ_k p_k P_k Π_{j nearer}(1 − P_j). With exact poses
///  (cov 0, along_sd 0) and P(exists) 1 every P_k is the old step and this is the old cover exactly (the nearest box crossed).
///  A camera INSIDE a claim's box (at its mean pose) is a box the model has wrong there: it hides nothing from it.
[[nodiscard]] inline ObjectCover object_cover(const Eigen::Vector3d& cam, const rc::door::Aperture& ap,
                                              std::span<const rc::exclusion::Claim> objects, float along_sd = 0.0f)
{
    ObjectCover out;
    if (objects.empty() or not (ap.w > 0.0f) or not (ap.h > 0.0f)) return out;
    constexpr int kGrid = 9;
    const Eigen::Vector2f c = ap.centre_xy();
    struct Pk { double p, key, prior; };
    std::vector<Pk> pk;
    pk.reserve(objects.size());
    std::vector<Eigen::Matrix2d> S;
    std::vector<detail::Rect> R;
    std::vector<double> pe;
    for (const auto& o : objects) { S.push_back(relative_cov(o, ap.wall_u, along_sd)); R.push_back(detail::rect_of(o)); pe.push_back(claim_p_exists(o)); }
    double hidden = 0.0, conf = 0.0;
    for (int i = 0; i < kGrid; ++i)
        for (int j = 0; j < kGrid; ++j)
        {
            const float sa = (float(i) + 0.5f) / kGrid - 0.5f, sz = (float(j) + 0.5f) / kGrid;
            const Eigen::Vector2f xy = c + sa * ap.w * ap.wall_u;
            const Eigen::Vector3d p(xy.x(), xy.y(), double(ap.floor_z) + double(sz) * ap.h);
            pk.clear();
            for (std::size_t k = 0; k < objects.size(); ++k)
            {
                const auto& o = objects[k];
                const double t_nom = segment_box_entry(cam, p, o);   // the step at the mean pose: the ordering key, and the camera-inside rule
                // the stretch of the sightline inside the claim's height band (an unknown band: all of it)
                double t0 = 0.0, t1 = 1.0;
                if (o.has_z())
                {
                    const double dz = p.z() - cam.z();
                    if (std::abs(dz) < 1e-12) { if (cam.z() < o.z0 or cam.z() > o.z1) continue; }
                    else
                    {
                        double ta = (double(o.z0) - cam.z()) / dz, tb = (double(o.z1) - cam.z()) / dz;
                        if (ta > tb) std::swap(ta, tb);
                        t0 = std::max(t0, ta); t1 = std::min(t1, tb);
                        if (t0 > t1) continue;
                    }
                }
                // the camera inside the mean box: nothing hidden by it (segment_box_entry's rule, kept)
                {
                    const Eigen::Vector2d d(cam.x() - R[k].c.x(), cam.y() - R[k].c.y());
                    if (std::abs(d.dot(R[k].ex)) <= R[k].hx and std::abs(d.dot(R[k].ey)) <= R[k].hy and o.contains_z(float(cam.z()))) continue;
                }
                const Eigen::Vector3d A = cam + t0 * (p - cam), B = cam + t1 * (p - cam);
                const SignedGap g = detail::seg_rect_gap(A.head<2>(), B.head<2>(), R[k]);
                const double P = pe[k] * detail::p_meet(g, S[k], true);
                if (not (P > 0.0)) continue;
                // ordering: where the sightline enters the mean box; a box the mean sightline misses, where it passes its centre
                double key = t_nom;
                if (not std::isfinite(key))
                {
                    const Eigen::Vector2d sd = (p - cam).head<2>();
                    const double L2 = sd.squaredNorm();
                    key = L2 > 0.0 ? std::clamp((R[k].c - cam.head<2>()).dot(sd) / L2, 0.0, 1.0) : 0.0;
                }
                pk.push_back({P, key, double(confusion_prior(object_class(o.node)).mean())});
            }
            if (pk.empty()) continue;
            std::ranges::sort(pk, {}, &Pk::key);
            double clear = 1.0;
            for (const auto& q : pk) { conf += q.prior * q.p * clear; clear *= 1.0 - q.p; }
            hidden += 1.0 - clear;
        }
    constexpr double n = double(kGrid * kGrid);
    out.hidden = float(hidden / n);
    out.confusion = float(conf / n);
    return out;
}

/// ★PASSAGE OCCUPANCY (owner ruling 2026-12-14, tourDY door_25). A door implies a passage: the aperture's width along the wall, the
///  leaf's reach w across it on BOTH faces (to swing it and to walk through it), floor to lintel. A solid standing in it makes the door
///  unusable: under D that is possible only if the door is blocked by it, with probability eps(class) — small for an immovable
///  panel-front (refrigerator, wardrobe, cabinet, shelving: the confusion_prior list), ~1 for a movable thing (a chair, a box, a person)
///  — while under N (no door) an object against a wall is ordinary. Per claim k, p_k = P(k exists) · P(k's box meets the passage | its
///  position posterior and the place's along-wall sd) (detail::p_meet, an open volume: touching is not occupying), and
///      l_occ = Σ_k ln[(1 − p_k) + p_k eps_k]      (claims independent; 0 when nothing stands in the passage)
///  is the log-ratio of the observation "these solids stand here" under D against N, a fact about the PLACE (one term, every cycle,
///  against the current claims), not a view's trial. No threshold: a vague or improbable claim (wide posterior, low P(exists)) weighs
///  by exactly its probability of standing there. eps ∈ (0, 1] (a probability; eps = 0 would make a blocked door impossible).
struct PassageTerm { float ell = 0.0f; float p_max = 0.0f; };
[[nodiscard]] inline PassageTerm passage_occupancy(const rc::door::Aperture& ap, std::span<const rc::exclusion::Claim> objects, float along_sd,
                                                   float eps_immovable, float eps_movable)
{
    PassageTerm out;
    if (objects.empty() or not (ap.w > 0.0f) or not (ap.h > 0.0f)) return out;
    const Eigen::Vector2d u = ap.wall_u.cast<double>(), n = ap.across_u().cast<double>();
    const detail::Rect passage{ap.centre_xy().cast<double>(), u, n, 0.5 * double(ap.w), double(ap.w)};
    const auto eps_of = [](float e) { return std::isfinite(e) ? std::clamp(double(e), 1e-12, 1.0) : 1.0; };   // clamp: a probability, > 0
    double ell = 0.0;
    for (const auto& o : objects)
    {
        if (not o.overlaps_z(ap.floor_z, ap.floor_z + ap.h)) continue;   // above the lintel (a hood, a wall unit): not in the passage
        const double eps = eps_of(is_panel_front(object_class(o.node)) ? eps_immovable : eps_movable);
        if (eps >= 1.0) continue;   // no constraint from this class: the term is exactly 0
        const double p = claim_p_exists(o) * detail::p_meet(detail::rect_rect_gap(passage, detail::rect_of(o)), relative_cov(o, ap.wall_u, along_sd), false);
        if (not (p > 0.0)) continue;
        ell += std::log1p(-p * (1.0 - eps));
        out.p_max = std::max(out.p_max, float(p));
    }
    out.ell = float(ell);
    return out;
}
}  // namespace rc::door::core
