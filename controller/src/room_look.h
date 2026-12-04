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
// WHICH WAY. The reachable uncovered set (Coverage::reachable_from: seen from the camera centre of the heading that faces it, and
// resolvable under the pose covariance) is, from c, a set of bearing intervals outside the current wedge. Turning CCW by R and CW by L
// covers them iff each lies within the wedge swept; the cost of the turn is min(2R+L, R+2L) (one way, then back). Exact over the
// splits of the sorted intervals (Coverage::plan). Two executors:
//   · the ENTRY look (EntryLook): one explicit in-place turn per leg (RelativeMotion accumulates the turn, so a leg > pi is turned
//     the planned way), far enough that the leading edge passes the leg's end even when the pivot stops its tolerance short;
//   · the PLACE look (an aligner handed a facing, turned the SHORT way): a held gaze step (Gaze) of at most
//     Coverage::aligner_step_max = min(hfov, pi) - tol (M4: derived — overlap and short-way).
// Turning along the chosen leg lowers its cost by the angle turned and leaves the other's unchanged, so the choice never flips mid-leg.
// TERMINATION (review I1): plans are made from the pose that was CREDITED; the camera centre moves with the turn (Rig::cam, the ZED
// sits 7.5 cm behind the rotation centre); a piece counts only if resolvable at the pose covariance and the camera's 1/fx; and
// every look carries a 2*pi TurnBudget (a full turn has faced every heading) — the bound that holds whatever the noise.
//
// THE POLYGON ARRIVING LATE OR CHANGING. Coverage is not stored against the polygon: the stay keeps the camera POSES that added
// coverage (key poses) and re-derives the covered intervals whenever the polygon differs from the one they were computed on.
// Before any polygon exists every pose is kept; when it arrives they are replayed (the robot's earlier looks count) and pruned to
// the ones that add coverage. A pose that added nothing under the old polygon is dropped, so a polygon that GROWS shows its new
// boundary as uncovered — the look errs toward looking again, never toward skipping. A new room (`reset`) starts empty.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <functional>
#include <string>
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

/// The camera rig on the base: rotation centre (base position), base theta (the controller's: forward = theta + pi/2), the
/// optical centre in the robot frame (x right, y forward — the ZED: (0, -0.075), ROBOT_GEOMETRY.md) and the axis's heading
/// relative to the robot's forward. cam(theta) is the camera pose at base heading theta: the centre MOVES as the base turns.
struct Rig
{
    P base;
    double theta = 0.0;
    P mount;
    double mount_yaw = 0.0;
    [[nodiscard]] CamPose cam(double th) const
    {
        const double c = std::cos(th), s = std::sin(th);
        return {{base.x + c * mount.x - s * mount.y, base.y + s * mount.x + c * mount.y}, th + std::numbers::pi / 2.0 + mount_yaw};
    }
    /// a rig whose camera sits on the rotation centre (the exact, fixed-centre geometry)
    [[nodiscard]] static Rig at(const CamPose &cp) { return {cp.c, cp.heading - std::numbers::pi / 2.0, {}, 0.0}; }
};

/// What localises a boundary point from the camera: the pose posterior's position and yaw standard deviations (the localiser's
/// published covariance) and the camera's angular resolution (1/fx rad per pixel at the image centre). All 0 = exact.
struct Sigma
{
    double xy = 0.0, yaw = 0.0, pixel = 0.0;
    [[nodiscard]] double angular() const { return std::hypot(yaw, pixel); }
};

/// ★ THE TURN BUDGET — the bound that ends every look whatever the geometry, the pose noise or the plan (review I1): a camera
///   turned through a full 2*pi from one spot has faced every heading there, so nothing a further turn could add exists in the
///   model's own terms. Fed the heading actually held each cycle (accumulated, unwrapped).
struct TurnBudget
{
    double turned = 0.0;
    std::optional<double> last;
    void observe(double heading)
    {
        if (last.has_value()) turned += std::abs(std::remainder(heading - *last, 2.0 * std::numbers::pi));
        last = heading;
    }
    [[nodiscard]] bool spent() const { return turned >= 2.0 * std::numbers::pi; }
    [[nodiscard]] double left() const { return std::max(0.0, 2.0 * std::numbers::pi - turned); }
    void reset() { turned = 0.0; last.reset(); }
};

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

    /// A camera pose of this stay. Kept only if it adds coverage. With no polygon yet to judge it against (M7), kept only if it
    /// differs from the last kept one by more than the pose's own standard deviation — in position (sigma.xy) or in heading
    /// (sigma.angular(), the pose's yaw std combined with the camera's angular resolution): a pose the localiser cannot tell apart
    /// from the last one adds no view. sigma 0 (no claim) keeps every distinct pose.
    void add(const CamPose &cp, const Sigma &sigma = {})
    {
        if (not valid())
        {
            if (not poses_.empty())
            {
                const CamPose &l = poses_.back();
                const P d = cp.c - l.c;
                // ⚠ THRESHOLD (flagged, review m5/M7): the same 1-sigma cut, here only bounding memory before the polygon exists
                if (not (std::hypot(d.x, d.y) > sigma.xy) and not (std::abs(std::remainder(cp.heading - l.heading, kTwoPi)) > sigma.angular()))
                    return;
            }
            poses_.push_back(cp);
            return;
        }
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

    /// ★ WHAT THE TURN CAN STILL ADD, judged as the turn will really see it (review I1):
    ///   (1) the camera centre MOVES with the turn — c(theta) = base + R(theta)·mount (the ZED is 7.5 cm behind the rotation
    ///       centre) — so a piece counts only where it is in line of sight from the camera centre of the heading that FACES it;
    ///   (2) a piece counts only if it is RESOLVABLE under the pose posterior: its length along the wall must exceed the standard
    ///       deviation with which a point on it is located from there, sqrt(sigma_xy^2 + r^2 (sigma_yaw^2 + pixel^2)) / |sin(incidence)|
    ///       (sigma_xy, sigma_yaw: the localiser's pose covariance; pixel: the camera's angular resolution 1/fx; incidence: the
    ///       angle between the ray and the wall — a wall seen edge-on is located nowhere). A gap the localiser cannot tell apart from
    ///       covered boundary carries no weight. One standard deviation, no multiplier; sigma 0 = the exact geometry.
    [[nodiscard]] std::vector<Piece> reachable_from(const Rig &rig, const Sigma &sigma) const
    {
        std::vector<Piece> out;
        if (not valid()) return out;
        const CamPose now = rig.cam(rig.theta);
        for (const auto &pc : uncovered_from(now.c))
        {
            const P a = poly_[pc.edge], d = poly_[(pc.edge + 1) % poly_.size()] - a;
            const double len = std::hypot(d.x, d.y);
            if (not (len > 0.0)) continue;
            const P mid = a + (0.5 * (pc.a + pc.b)) * d;
            // the base heading that puts the optical axis on the piece (bearing from the rotation centre; the mount's lateral
            // offset is zero on this robot and its fore-aft offset does not change the bearing to first order)
            const double facing = std::atan2(mid.y - rig.base.y, mid.x - rig.base.x);
            const CamPose then = rig.cam(facing - std::numbers::pi / 2.0 - rig.mount_yaw);
            const Spans there = subtract(line_of_sight(then.c, poly_, pc.edge), covered_[pc.edge]);
            for (const auto &[x0, x1] : there)
            {
                const double lo = std::max(x0, pc.a), hi = std::min(x1, pc.b);
                if (not (lo < hi)) continue;
                const P q = a + (0.5 * (lo + hi)) * d, v = q - then.c;
                const double r = std::hypot(v.x, v.y);
                const double sin_inc = r > 0.0 ? std::abs(cross(d, v)) / (len * r) : 0.0;
                const double loc = std::sqrt(sigma.xy * sigma.xy + r * r * (sigma.yaw * sigma.yaw + sigma.pixel * sigma.pixel));
                if (not (sin_inc > 0.0)) continue;   // edge-on: not located at all
                // ⚠ THRESHOLD (flagged, review m5): a keep/drop at ONE standard deviation (an implicit k = 1). Termination does not
                //   rest on it (TurnBudget and EntryLook's progress / clear-turn ends do); it only stops the look aiming at slivers
                //   the localiser cannot resolve. Model-level replacement: weight each piece by P(genuinely unseen | pose posterior)
                //   and plan on the expected unseen length sum(len * P) instead of a set; then this cut goes.
                if ((hi - lo) * len > loc / sin_inc) out.push_back({pc.edge, lo, hi});
            }
        }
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

    /// The turn that covers what is still reachable from `rig` (header: WHICH WAY). nullopt = nothing reachable is left (or no
    /// polygon / no FoV to judge it with). Planned from the same pose that was last add()ed (review I1: credit and plan agree).
    struct Leg
    {
        int dir = 0;              ///< +1 CCW (left), -1 CW
        double to_edge = 0.0;     ///< turn that brings the wedge's leading edge onto the leg's farthest reachable bearing
        double to_axis = 0.0;     ///< turn that puts the optical axis on it (to_edge + hfov/2)
        double unseen_m = 0.0;    ///< resolvable boundary length still reachable
        double cost = 0.0;        ///< the whole sweep this first leg belongs to: min over the plan of 2R+L / R+2L
    };
    /// Every way to sweep what is reachable: one per split of the sorted bearing intervals and per first direction, CHEAPEST FIRST
    /// (the sweep length). The executor takes the first whose turn is clear and falls back along the list (fix round 2: a refused
    /// direction is not a veto). Also the turn each direction needs before its leading edge reaches ANY unfaced bearing
    /// (`near_ccw` / `near_cw`): a partial turn shorter than that adds nothing. Empty `legs` = nothing reachable is left.
    struct Options { std::vector<Leg> legs; double near_ccw = 0.0, near_cw = 0.0, unseen_m = 0.0; };
    [[nodiscard]] Options options(const Rig &rig, const Sigma &sigma) const
    {
        Options out;
        const auto pieces = reachable_from(rig, sigma);
        if (pieces.empty()) return out;
        const CamPose now = rig.cam(rig.theta);
        // each piece as a CCW bearing interval [lo, hi] relative to the current axis, in [0, 2pi)
        std::vector<Span> iv;
        for (const auto &pc : pieces)
        {
            const P a = poly_[pc.edge], d = poly_[(pc.edge + 1) % poly_.size()] - a;
            out.unseen_m += (pc.b - pc.a) * std::hypot(d.x, d.y);
            const P qa = a + pc.a * d - now.c, qb = a + pc.b * d - now.c;
            const double ta = std::atan2(qa.y, qa.x), tb = std::atan2(qb.y, qb.x);
            const double span = std::remainder(tb - ta, kTwoPi);
            const double lo = wrap_2pi((span >= 0.0 ? ta : tb) - now.heading), hi = lo + std::abs(span);
            if (hi <= kTwoPi) iv.emplace_back(lo, hi);
            else { iv.emplace_back(lo, kTwoPi); iv.emplace_back(0.0, hi - kTwoPi); }
        }
        iv = unite(std::move(iv));
        if (iv.empty()) { out.unseen_m = 0.0; return out; }   // only zero-width pieces: nothing to turn for
        const double half = 0.5 * hfov_;
        out.near_ccw = std::max(0.0, iv.front().first - half);
        out.near_cw = std::max(0.0, kTwoPi - iv.back().second - half);
        // split k: the first k intervals (lowest CCW bearing) by a CCW leg of R, the rest by a CW leg of L; a two-leg turn pays its
        // first leg twice (there and back)
        for (std::size_t k = 0; k <= iv.size(); ++k)
        {
            const double R = k == 0 ? 0.0 : std::max(0.0, iv[k - 1].second - half);
            const double L = k == iv.size() ? 0.0 : std::max(0.0, kTwoPi - iv[k].first - half);
            if (R > 0.0) out.legs.push_back({.dir = +1, .to_edge = R, .to_axis = iv[k - 1].second, .unseen_m = out.unseen_m, .cost = L > 0.0 ? 2.0 * R + L : R});
            if (L > 0.0) out.legs.push_back({.dir = -1, .to_edge = L, .to_axis = kTwoPi - iv[k].first, .unseen_m = out.unseen_m, .cost = R > 0.0 ? R + 2.0 * L : L});
        }
        std::ranges::stable_sort(out.legs, {}, &Leg::cost);
        return out;
    }
    /// The cheapest leg (nullopt: everything reachable is already inside the wedge, or nothing is left).
    [[nodiscard]] std::optional<Leg> plan(const Rig &rig, const Sigma &sigma) const
    {
        auto o = options(rig, sigma);
        if (o.legs.empty()) return std::nullopt;
        return o.legs.front();
    }
    /// Boundary length covered in this stay (sigma-free: the progress measure, review m1).
    [[nodiscard]] double covered_length() const
    {
        double m = 0.0;
        if (not valid()) return m;
        for (std::size_t i = 0; i < poly_.size(); ++i)
        {
            const P e = poly_[(i + 1) % poly_.size()] - poly_[i];
            m += std::hypot(e.x, e.y) * measure(covered_[i]);
        }
        return m;
    }

    /// The gaze step for an ALIGNER (a facing goal turned the short way): along the planned leg, at most `step_max` ahead of the
    /// axis. nullopt = nothing reachable is left.
    [[nodiscard]] std::optional<double> look_heading(const Rig &rig, const Sigma &sigma, double step_max) const
    {
        const auto leg = plan(rig, sigma);
        if (not leg.has_value()) return std::nullopt;
        const double h = rig.cam(rig.theta).heading;
        return std::remainder(h + leg->dir * std::min(leg->to_axis, step_max), kTwoPi);
    }
    /// Exact, fixed-centre form (mount at the rotation centre, sigma 0) — the geometry tests' entry point.
    [[nodiscard]] std::optional<double> look_heading(const CamPose &now) const
    {
        return look_heading(Rig::at(now), Sigma{}, aligner_step_max(hfov_, 0.0));
    }

    /// ★ M4 — THE LARGEST GAZE STEP AN ALIGNER CAN BE HANDED: the new wedge must overlap the last one even when the aligner stops
    ///   `tol` short (step <= hfov - tol), and the aim must be turned the way it was planned, i.e. less than half a turn away
    ///   (step < pi; aligners take the short way). Any step in (tol, min(hfov, pi) - tol] ends and leaves no gap; the largest
    ///   halves the re-aims (and the local policy's re-plans) of the old hfov/2 choice. Derived, not chosen.
    [[nodiscard]] static double aligner_step_max(double hfov, double tol) { return std::min(hfov, std::numbers::pi) - tol; }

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

/// ★ THE ENTRY LOOK'S ORDERS (fix rounds 1-2): right after a crossing the look is a short sequence of explicit in-place turns
///   ("turn <deg>", controller_relative_motion.h — it accumulates the turn, so a leg longer than pi is turned the way it was planned,
///   and it refuses a pivot whose swept footprint is not free). Each order is the cheapest planned leg WHOSE TURN IS CLEAR (`clear`:
///   the largest prefix of a signed turn the executor's own swept-footprint test passes), far enough that the wedge's leading edge
///   passes the leg's farthest reachable bearing even when the pivot stops its tolerance short (to_edge + tol). A REFUSED or FAILED
///   direction is not a veto (fix round 2: S02/S06 lost the bathroom look over a clip 8-26 deg into a right turn while the left was
///   the way to the toilet): it is blocked from this spot and the other legs are tried — the cheapest clear one, else the longest clear
///   PARTIAL arc that still reaches an unfaced bearing. After each order the plan is re-derived from the coverage the turn produced.
///   It ENDS, whichever comes first:
///     · nothing reachable and resolvable is left (the geometric completion);
///     · no clear turn, in either direction, reaches an unfaced bearing (every reachable arc tried);
///     · a COMPLETED order did not increase the covered boundary (its prediction failed; measured sigma-free, review m1);
///     · the turn budget is spent (2*pi actually turned, observed only while an order runs — review m2).
class EntryLook
{
public:
    using ClearFn = std::function<double(double)>;   ///< signed turn wanted -> the largest clear prefix (same sign, |.| <= |wanted|)
    /// The next order (signed rad, + = CCW/left) or why the look ends.
    [[nodiscard]] std::optional<double> next(const Coverage::Options &o, double covered_m, const ClearFn &clear, double tol,
                                             const TurnBudget &budget, std::string &why)
    {
        if (o.legs.empty()) { why = "everything reachable from here has been faced"; return std::nullopt; }
        if (completed_ and not (covered_m > last_covered_))
        { why = std::format("the last turn added no coverage ({:.2f} m left, not reachable from here)", o.unseen_m); return std::nullopt; }
        completed_ = false;
        if (not (budget.left() > tol)) { why = "a full turn: every heading has been faced"; return std::nullopt; }
        const auto blocked = [&](int dir) { return dir > 0 ? blocked_ccw_ : blocked_cw_; };
        attempts_.clear();
        for (const auto &leg : o.legs)   // cheapest first: the first whose whole turn is clear
        {
            if (blocked(leg.dir)) continue;
            const double want = leg.dir * std::min(leg.to_edge + tol, budget.left());
            const double c = clear(want);
            if (std::abs(c) >= std::abs(want)) return issue(want, covered_m);
            attempts_ += std::format("{}{:.0f} deg clear only to {:.0f}; ", leg.dir > 0 ? "left " : "right ", std::abs(want) * 180.0 / std::numbers::pi,
                                     c * 180.0 / std::numbers::pi);
        }
        // no whole leg is clear: the longest clear partial arc that still reaches an unfaced bearing
        std::optional<double> best;
        double best_gain = 0.0;
        for (const int dir : {+1, -1})
        {
            if (blocked(dir)) continue;
            const double near = dir > 0 ? o.near_ccw : o.near_cw;
            const double c = std::abs(clear(dir * budget.left()));
            if (c - near > best_gain) { best_gain = c - near; best = dir * c; }
        }
        if (best.has_value()) return issue(*best, covered_m);
        why = "no clear turn in either direction reaches an unfaced part of the room from here" +
              (attempts_.empty() ? std::string{} : " (" + attempts_.substr(0, attempts_.size() - 2) + ")");
        return std::nullopt;
    }
    /// The order just issued ended: completed (Done) or not (refused at start / failed / timed out — its direction is blocked here).
    void ended(double order, bool completed)
    {
        if (completed) { completed_ = true; return; }
        (order > 0.0 ? blocked_ccw_ : blocked_cw_) = true;
    }
    [[nodiscard]] int orders() const { return orders_; }
    [[nodiscard]] const std::string &attempts() const { return attempts_; }

private:
    double issue(double order, double covered_m)
    {
        last_covered_ = covered_m;
        ++orders_;
        return order;
    }
    double last_covered_ = 0.0;
    bool completed_ = false, blocked_ccw_ = false, blocked_cw_ = false;
    int orders_ = 0;
    std::string attempts_;
};
}  // namespace rc::look
