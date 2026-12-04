#pragma once
// room_look.h — THE ROOM LOOK: which part of the room's boundary has the camera not yet faced in this stay, and which way to
// turn to face it. Pure: no DSR, no Qt. ControllerSession feeds it every cycle (room_look_* in controller_session.cpp).
//
// WHY (toilet-view-check.md, g1x batch 1): in 3 of 12 first bathroom stays the toilet was NEVER inside the ZED's horizontal FoV,
// though the robot stood 1.9-2.3 m from it with a clear sight line; it faced S/SW/E the whole stay. Every stay with the toilet in
// view detected it. The cause is the viewpoint, not the detector. Nothing in the controller asked where the camera had pointed.
//
// THE MODEL. "Seen" is the ZED frustum's horizontal wedge (hfov from the sensor's published intrinsics, 2·atan(W/2fx)) from every
// camera pose of this stay, against the room polygon's boundary, with the polygon's own walls occluding (exact: per edge, the
// wedge and every other edge's shadow are linear constraints on the edge parameter t, so a pose covers a union of t-intervals).
// No range limit (the room is the range: toilet-view-check found range never binding; flagged in the report), no furniture.
// What a turn in place at camera position c can still add is the boundary visible from c (line of sight, walls occluding) that no
// pose of the stay has covered: `uncovered_from(c)`. The look is DONE at c when that set is empty — geometric completion, no
// fraction, no angle constant: a full turn at c covers everything visible from c, so it always ends.
//
// WHICH WAY. The uncovered set, seen from c, is a set of bearing intervals outside the current wedge. Turning CCW by R and CW by L
// covers them iff each lies within the wedge swept; the cost of the turn is min(2R+L, R+2L) (one way, then back). Exact over the
// splits of the sorted intervals. The answer is a GAZE STEP along the cheaper first leg: the heading at most half a FoV ahead
// (hfov/2), or the farthest uncovered bearing of that leg if nearer. Half a FoV because (1) every aligner turns the SHORT way to a
// heading, so an aim more than pi away would be turned toward the other way (a measured flip in the first version of this test),
// and hfov/2 < pi for any camera; (2) consecutive wedges then overlap, so no sliver is skipped; (3) while anything is left on the
// leg the aim stays >= hfov/2 beyond the axis — far outside any aligner tolerance — so the aligner never declares the turn done
// before the coverage does. The plan is re-derived from the coverage every cycle: turning along the chosen leg lowers its cost by
// the angle turned and leaves the other's unchanged (the wedge's trailing edge only re-covers covered boundary), so the choice never
// flips mid-leg. When a leg's side is covered, the next cycle's plan is the other leg; when nothing is left, nullopt.
//
// THE POLYGON ARRIVING LATE OR CHANGING. Coverage is not stored against the polygon: the stay keeps the camera POSES that added
// coverage (key poses) and re-derives the covered intervals whenever the polygon differs from the one they were computed on.
// Before any polygon exists every pose is kept; when it arrives they are replayed (the robot's earlier looks count) and pruned to
// the ones that add coverage. A pose that added nothing under the old polygon is dropped, so a polygon that GROWS shows its new
// boundary as uncovered — the look errs toward looking again, never toward skipping. A new room (`reset`) starts empty.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace rc::look
{
struct P { double x = 0.0, y = 0.0; };
inline P operator-(P a, P b) { return {a.x - b.x, a.y - b.y}; }
inline P operator+(P a, P b) { return {a.x + b.x, a.y + b.y}; }
inline P operator*(double s, P a) { return {s * a.x, s * a.y}; }
inline double cross(P a, P b) { return a.x * b.y - a.y * b.x; }
inline bool operator==(P a, P b) { return a.x == b.x and a.y == b.y; }

/// A camera pose in the room frame: the optical centre and the heading of the optical axis (atan2 convention; the controller's
/// forward heading = theta + pi/2, the camera mounted along it).
struct CamPose { P c; double heading = 0.0; };

using Span = std::pair<double, double>;   ///< [a, b] on an edge's parameter t in [0, 1]
using Spans = std::vector<Span>;

/// A piece of the boundary: edge i (vertex i -> i+1), parameter range [a, b].
struct Piece { std::size_t edge = 0; double a = 0.0, b = 0.0; };

constexpr double kTwoPi = 2.0 * std::numbers::pi;
inline double wrap_2pi(double a) { a = std::fmod(a, kTwoPi); return a < 0.0 ? a + kTwoPi : a; }

// ── interval arithmetic on [0, 1] ─────────────────────────────────────────────────────────────────────────────────────────────
/// The t-range where g0 + t*g1 >= 0, intersected with [lo, hi] (empty: a > b).
inline Span clip_linear(double g0, double g1, Span in)
{
    if (g1 == 0.0) return g0 >= 0.0 ? in : Span{1.0, 0.0};
    const double r = -g0 / g1;
    return g1 > 0.0 ? Span{std::max(in.first, r), in.second} : Span{in.first, std::min(in.second, r)};
}
inline bool empty(Span s) { return not (s.first < s.second); }
inline Spans unite(Spans s)
{
    std::ranges::sort(s);
    Spans out;
    for (const auto &x : s)
    {
        if (empty(x)) continue;
        if (not out.empty() and x.first <= out.back().second) out.back().second = std::max(out.back().second, x.second);
        else out.push_back(x);
    }
    return out;
}
/// a minus b (both united)
inline Spans subtract(const Spans &a, const Spans &b)
{
    Spans out;
    for (auto [lo, hi] : a)
    {
        double cur = lo;
        for (const auto &[blo, bhi] : b)
        {
            if (bhi <= cur or blo >= hi) continue;
            if (blo > cur) out.emplace_back(cur, blo);
            cur = std::max(cur, bhi);
            if (cur >= hi) break;
        }
        if (cur < hi) out.emplace_back(cur, hi);
    }
    return out;
}
inline double measure(const Spans &s) { double m = 0.0; for (const auto &[a, b] : s) m += b - a; return m; }

// ── visibility of one edge from one point ─────────────────────────────────────────────────────────────────────────────────────
/// The parts of edge (a, b) in line of sight from p: [0, 1] minus the shadow of every other polygon edge. The shadow of segment
/// (u, v) on q(t) = a + t(b-a) is {q in the wedge p sees (u, v) under, and on the far side of line uv}: three linear constraints.
inline Spans line_of_sight(P p, const std::vector<P> &poly, std::size_t i)
{
    const std::size_t n = poly.size();
    const P a = poly[i], d = poly[(i + 1) % n] - poly[i];
    Spans shadows;
    for (std::size_t j = 0; j < n; ++j)
    {
        if (j == i) continue;
        P u = poly[j], v = poly[(j + 1) % n];
        double w = cross(u - p, v - p);
        if (w == 0.0) continue;                 // seen edge-on: it occludes nothing of measure
        if (w < 0.0) { std::swap(u, v); w = -w; }
        // q - p = (a - p) + t d
        const P ap = a - p;
        Span s{0.0, 1.0};
        s = clip_linear(cross(u - p, ap), cross(u - p, d), s);     // CCW of the ray to u
        s = clip_linear(cross(ap, v - p), cross(d, v - p), s);     // CW of the ray to v
        // far side of line uv from p: sign(cross(v-u, q-u)) opposite to sign(cross(v-u, p-u))
        const P e = v - u;
        const double side_p = cross(e, p - u);
        const double g0 = cross(e, a - u), g1 = cross(e, d);
        s = side_p < 0.0 ? clip_linear(g0, g1, s) : clip_linear(-g0, -g1, s);
        if (not empty(s)) shadows.push_back(s);
    }
    return subtract({{0.0, 1.0}}, unite(std::move(shadows)));
}

/// The parts of edge (a, b) inside the horizontal wedge of half-angle hfov/2 about `heading` from p. A wedge narrower than pi is
/// the intersection of two half-planes; a wider one the complement of the blind wedge (itself narrower than pi).
inline Spans in_wedge(P p, double heading, double hfov, P a, P b)
{
    if (hfov >= kTwoPi) return {{0.0, 1.0}};
    const P d = b - a, ap = a - p;
    const auto half_planes = [&](double h, double half) -> Span
    {
        const P ur{std::cos(h - half), std::sin(h - half)}, ul{std::cos(h + half), std::sin(h + half)};
        Span s{0.0, 1.0};
        s = clip_linear(cross(ur, ap), cross(ur, d), s);            // CCW of the right edge
        s = clip_linear(-cross(ul, ap), -cross(ul, d), s);          // CW of the left edge
        return s;
    };
    if (hfov < std::numbers::pi)
    {
        const Span s = half_planes(heading, 0.5 * hfov);
        return empty(s) ? Spans{} : Spans{s};
    }
    const Span blind = half_planes(heading + std::numbers::pi, 0.5 * (kTwoPi - hfov));
    return subtract({{0.0, 1.0}}, empty(blind) ? Spans{} : Spans{blind});
}

// ── the stay's coverage ───────────────────────────────────────────────────────────────────────────────────────────────────────
class Coverage
{
public:
    /// A new stay (room switch): nothing seen, no poses.
    void reset() { poses_.clear(); covered_.clear(); poly_.clear(); }

    /// The camera's horizontal FoV (rad). A changed value re-derives the coverage from the kept poses.
    void set_hfov(double hfov)
    {
        if (hfov == hfov_) return;
        hfov_ = hfov;
        rebuild();
    }
    [[nodiscard]] double hfov() const { return hfov_; }

    /// The room polygon now. Identical: nothing to do. Different (late arrival, a refit): coverage re-derived from the kept poses.
    void set_polygon(const std::vector<P> &poly)
    {
        if (poly.size() == poly_.size() and std::ranges::equal(poly, poly_)) return;
        poly_ = poly;
        rebuild();
    }
    [[nodiscard]] bool has_polygon() const { return poly_.size() >= 3; }

    /// A camera pose of this stay. Kept only if it adds coverage (or there is no polygon yet to judge it against).
    void add(const CamPose &cp)
    {
        if (not valid()) { poses_.push_back(cp); return; }
        if (credit(cp)) poses_.push_back(cp);
    }

    /// What a turn in place at c can still add: boundary in line of sight from c that no pose of the stay has covered.
    [[nodiscard]] std::vector<Piece> uncovered_from(P c) const
    {
        std::vector<Piece> out;
        if (not valid()) return out;
        for (std::size_t i = 0; i < poly_.size(); ++i)
            for (const auto &[a, b] : subtract(line_of_sight(c, poly_, i), covered_[i])) out.push_back({i, a, b});
        return out;
    }

    /// Boundary length never covered in this stay, from anywhere (the stay's report, not a decision).
    [[nodiscard]] double uncovered_length() const
    {
        double m = 0.0;
        if (not valid()) return m;
        for (std::size_t i = 0; i < poly_.size(); ++i)
        {
            const P e = poly_[(i + 1) % poly_.size()] - poly_[i];
            m += std::hypot(e.x, e.y) * (1.0 - measure(covered_[i]));
        }
        return m;
    }
    [[nodiscard]] std::size_t kept_poses() const { return poses_.size(); }

    /// The heading to put the optical axis on, from camera pose `now`, to cover what is still uncovered from there (header: WHICH
    /// WAY). nullopt = the look is done here (or there is no polygon / no FoV to judge it with). `now` must have been add()ed.
    [[nodiscard]] std::optional<double> look_heading(const CamPose &now) const
    {
        const auto pieces = uncovered_from(now.c);
        if (pieces.empty()) return std::nullopt;
        // each piece as a CCW bearing interval [lo, hi] relative to the current axis, in [0, 2pi)
        std::vector<Span> iv;
        for (const auto &pc : pieces)
        {
            const P a = poly_[pc.edge], d = poly_[(pc.edge + 1) % poly_.size()] - a;
            const P qa = a + pc.a * d - now.c, qb = a + pc.b * d - now.c;
            const double ta = std::atan2(qa.y, qa.x), tb = std::atan2(qb.y, qb.x);
            const double span = std::remainder(tb - ta, kTwoPi);
            const double lo = wrap_2pi((span >= 0.0 ? ta : tb) - now.heading), hi = lo + std::abs(span);
            if (hi <= kTwoPi) iv.emplace_back(lo, hi);
            else { iv.emplace_back(lo, kTwoPi); iv.emplace_back(0.0, hi - kTwoPi); }
        }
        iv = unite(std::move(iv));
        if (iv.empty()) return std::nullopt;
        const double half = 0.5 * hfov_;
        // split k: the first k intervals (lowest CCW bearing) by a CCW leg of R, the rest by a CW leg of L; a two-leg turn pays its
        // first leg twice (there and back)
        double best = std::numeric_limits<double>::infinity();
        std::optional<double> aim;
        const auto consider = [&](double cost, double heading) { if (cost < best) { best = cost; aim = heading; } };
        for (std::size_t k = 0; k <= iv.size(); ++k)
        {
            const double R = k == 0 ? 0.0 : std::max(0.0, iv[k - 1].second - half);
            const double L = k == iv.size() ? 0.0 : std::max(0.0, kTwoPi - iv[k].first - half);
            if (R > 0.0) consider(L > 0.0 ? 2.0 * R + L : R, now.heading + std::min(iv[k - 1].second, half));
            if (L > 0.0) consider(R > 0.0 ? R + 2.0 * L : L, now.heading - std::min(kTwoPi - iv[k].first, half));
        }
        if (not aim.has_value()) return std::nullopt;   // everything uncovered is already inside the wedge (not after add())
        return std::remainder(*aim, kTwoPi);
    }

private:
    [[nodiscard]] bool valid() const { return poly_.size() >= 3 and hfov_ > 0.0; }

    /// Add one pose's coverage; true if it covered anything new.
    bool credit(const CamPose &cp)
    {
        bool added = false;
        for (std::size_t i = 0; i < poly_.size(); ++i)
        {
            Spans seen;
            const Spans los = line_of_sight(cp.c, poly_, i);
            const Spans wedge = in_wedge(cp.c, cp.heading, hfov_, poly_[i], poly_[(i + 1) % poly_.size()]);
            for (const auto &[a, b] : los)
                for (const auto &[c, d] : wedge)
                    if (const Span s{std::max(a, c), std::min(b, d)}; not empty(s)) seen.push_back(s);
            if (seen.empty()) continue;
            if (measure(subtract(unite(seen), covered_[i])) > 0.0) added = true;
            seen.insert(seen.end(), covered_[i].begin(), covered_[i].end());
            covered_[i] = unite(std::move(seen));
        }
        return added;
    }
    void rebuild()
    {
        covered_.assign(poly_.size(), {});
        if (not valid()) return;
        std::vector<CamPose> kept;
        for (const auto &cp : poses_) if (credit(cp)) kept.push_back(cp);
        poses_ = std::move(kept);
    }

    double hfov_ = 0.0;
    std::vector<P> poly_;
    std::vector<Spans> covered_;     ///< per edge, the covered t-intervals (united)
    std::vector<CamPose> poses_;     ///< the stay's key poses (or every pose while there is no polygon)
};

/// ★ THE GAZE STEP, HELD. look_heading() is a step ahead of the axis, so it moves WITH the axis every cycle; handed to a goal that
///   re-plans on a changed yaw (the local policy's same_goal compares yaw against tol_yaw) it would re-plan every cycle. So the step
///   is held until the aligner reaches it (|aim - heading| <= tol, the aligner's OWN tolerance, not a new one) or the plan turns to
///   the other leg; then the next step is taken. nullopt from the plan (nothing left to see) drops it at once: the look ends now,
///   not after the held step. Called once per cycle with the same heading the aligner judges.
class Gaze
{
public:
    std::optional<double> step(std::optional<double> fresh, double heading, double tol)
    {
        if (not fresh.has_value()) { aim_.reset(); return std::nullopt; }
        if (aim_.has_value())
        {
            const double keep = std::remainder(*aim_ - heading, kTwoPi), now = std::remainder(*fresh - heading, kTwoPi);
            if (std::abs(keep) > tol and (keep > 0.0) == (now > 0.0)) return aim_;
        }
        aim_ = fresh;
        return aim_;
    }
    void reset() { aim_.reset(); }

private:
    std::optional<double> aim_;
};
}  // namespace rc::look
