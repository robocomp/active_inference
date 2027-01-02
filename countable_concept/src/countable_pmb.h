// countable_pmb.h — existence with UNDETECTED objects (PMB1 = Fable Q9 steps 1–4, owner 2026-12-05; review fix round 1). Pure math:
// Eigen only. No Qt, no DSR — the synthetic test (tests/pmb_test.cpp) runs this exact code.
//
// The model is the Poisson multi-Bernoulli construction for an unknown number of objects (Williams 2015, "Marginal multi-Bernoulli
// filters"; García-Fernández, Williams, Granström, Svensson 2018, "Poisson multi-Bernoulli mixture filter"):
//
//   UNDETECTED objects of the class: a Poisson intensity ρ_u(x) [objects / m²], per room. On each visit a room receives the class's
//   new-object rate λ_new (Tracker.LinkLambdaNew, objects per visit — ⚠ flagged a GUESS where it is read; not tuned here), spread
//   uniformly over the room's area; room area that appears later in the visit (the outline grows) receives the same density. On every
//   NEW mask frame every cell decays by (1 − P_D(x)) — looking at a place and seeing nothing there is evidence, whether or not a
//   candidate exists yet.
//
//   P_D(x) = the MEASURED detection probability of the class at the visibility of x (round 3, docs/superpowers/results/
//   2026-12-05-mask-correlation.md; common/concept_manifest/mask_pd_by_visibility.csv): a table of detected/eligible counts by
//   (in-FOV fraction of the box's horizontal angular extent) × (range), read as the Jeffreys posterior mean (D + ½)/(E + 1).
//   ⚠ IN-SAMPLE (base world, two dump runs, route-dependent). Visibility enters ONCE, through the table's two axes (review I1: the
//   pooled FD1 rate times the envelope counted it twice). The line of sight is blocked by the room's walls and by the footprints of
//   the known furniture (this class's nodes and every other concept's claims, whose vertical band overlaps the class's): a place
//   behind furniture is not looked at, so it does not decay (CONCEPT_AGENT_LIFECYCLE.md: occlusion HOLDS). A claim with no height
//   blocks every height — the HOLD direction.
//
//   Clutter: κ = λ_fa / A_view [false masks / m² / frame], λ_fa = the RESIDUAL false-mask rate of the class (false masks on no object
//   of another class; the table's `clutter` row, Jeffreys (k + ½)/frames), spread over the room area in the camera's view and line of
//   sight this frame. The rest of FD1's false masks are CONFUSIONS — a nightstand read as a table — and are modelled as such: a
//   known object of a confused class (a foreign claim) explains masks at its place at the measured P(mask c | c2 in view), with its
//   own two-state persistence (the table's `conf` rows). Together with this class's own nodes they form κ'(z), every explanation of
//   a mask that is neither a candidate nor a new object.
//
//   Correlated frames (round 3 measured lag-1 ρ 0.71–0.88 WITHIN visibility cells, per the dumps' 159 ms; the same CSV): the detector
//   is a two-state Markov chain, the model round 3 measured: given the object is there, a frame that follows a frame of the SAME look
//   detects it with
//        P(det | det before) = P_D + ρ_Δt(1 − P_D),   P(det | miss before) = P_D (1 − ρ_Δt),   P(det | no look before) = P_D,
//   ρ_Δt = r(Δt), the class's MEASURED detector ACF at the scene-time interval Δt between consecutive mask frames (rc::capture::LookAcf
//   and StreamClock, ET1; the round-2 AR(1) ρ^(Δt/Δt_meas) is gone — the ACF was measured not to be exponential).
//   A cell's consecutive in-view frames therefore decay it by (1 − P_D) once and by (1 − P_D(1 − ρ_Δt)) after; a candidate's hit and
//   miss use the conditional matching its previous frame. ⚠ ASSUMED, NOT MEASURED: out of view (P_D = 0) the chain restarts — the FD1
//   dumps hold too few re-entry pairs to test it (docs/superpowers/results/2026-12-05-mask-correlation.md). A class with no
//   within-cell variation (bed, toilet) has no ρ and runs independent.
//
//   A mask z that no node explains and no candidate gates:  a NEW candidate (Bernoulli) with
//        r = w D(z) / (w D(z) + κ),  D(z) = ∫ ρ_u(x) P_D(x) N(z; x, R) dx                     (Williams 2015, the new-track weight)
//   where w ∈ [0,1] is the mask's birth weight read as P(this observation is a valid sensor event). The cloud's SHAPE evidence does
//   not enter here: the class factor carries it after birth (review I6: counted once).
//
//   A candidate hit by a mask z:   LR = 1 + w P_D(x̂) (g(z)/κ' − 1),  g = N(z; x̂, P + R)   (exact: [w(P_D g + (1−P_D)κ') + (1−w)κ'] / κ')
//   κ'(z) = κ + Σ_nodes r_n P_D(x_n) N(z; x_n, P_n + R): a mask the tracker's gate left unassigned may still be a node's (Known below);
//   a new candidate's r uses the same κ'.
//   A candidate in view, no mask:  LR = 1 − P_D(x̂)
//   P_D(x̂) is marginalised over the candidate's position (Gauss–Hermite). Out of view (P_D = 0): unchanged, and its run restarts.
//
//   ★DECISION (flagged): a candidate becomes a graph NODE when r > ½. A node is the estimate "this object is in the scene" that
//   edges, affordances, exclusion claims and LTOM identities hang on; at equal cost for a false node and a missing one the Bayes
//   decision is the more probable hypothesis. It has no free value. Same kind of event as DW1's exists_map.
//
//   ★RECYCLING (flagged; Williams 2012, "Hybrid Poisson and multi-Bernoulli filters"): a candidate whose odds are no more than the
//   odds the undetected intensity alone gives a mask at its place — the SAME quantity as the spawn weight, with the candidate's own
//   kernel P + R and its last mask's w — carries no information beyond ρ_u. It returns to ρ_u as its PHD, r·N(x̂, P), spread over the
//   cells (mass conserved), not as a point (review I2).
//
//   ★GRID (flagged, a numerical RESOLUTION): see UndetectedGrid. ★kPdMax and the 3σ kernel truncation: see their comments.
#pragma once

#include <Eigen/Dense>

#include "../../common/capture_clock/capture_clock.h"         // rc::capture::LookAcf (ET1)
#include "../../common/capture_clock/mask_detection_table.h"  // rc::capture::DetectionTable, load_detection_table (ET1: one parser)

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rc::countable::pmb
{

// ── the measured detection table: ONE parser, shared (common/capture_clock/mask_detection_table.h, ET1) ─────────────────────────
using rc::capture::DetectionTable;
using rc::capture::load_detection_table;

struct Rates
{
    DetectionTable pd;          // measured P_D by visibility (+ residual clutter, confusions)
    float lambda_fa  = 0.0f;    // residual false masks per frame (pd.clutter_rate: on no object of another class)
    float lambda_new = 0.0f;    // LinkLambdaNew (GUESS)
    // THIS step's detector correlation r(Δt), read from the class's MEASURED ACF (rc::capture::LookAcf, ET1; the AR(1) ρ^(Δt/Δt_m) is
    // gone — the ACF is measured not to be exponential), Δt the scene-time interval between consecutive mask frames (StreamClock).
    float rho        = 0.0f;
    const rc::capture::LookAcf* acf = nullptr;   // for the confusers' persistence (below); nullptr ⇒ independent
    // A confusion's persistence at Δt: its measured lag-1 level at the table's interval, carried along the class detector's measured
    // ACF shape, r_conf(Δt) = ρ_conf · r(Δt) / r(Δt_meas). ⚠ The SHAPE is borrowed (no ACF of the confusion events was measured).
    float conf_rho(float rho_conf, float dt_s) const
    {
        if (acf == nullptr or not acf->valid() or not (dt_s > 0.0f) or not (pd.rho_dt_s > 0.0f)) return 0.0f;
        const double base = (*acf)(pd.rho_dt_s);
        return base > 0.0 ? std::clamp(float(rho_conf * (*acf)(dt_s) / base), 0.0f, 1.0f) : 0.0f;
    }
};

inline bool rates_valid(float lambda_fa) { return std::isfinite(lambda_fa) and lambda_fa > 0.0f; }

// A known object of ANOTHER class that this class's detector confuses with it (FD1: 282/283 table false masks lie on nightstands):
// a foreign claim whose class has a measured confusion. Its masks are explained by it, at the measured rate and persistence, like a
// node's own detection (the κ' term). The rate p applies while the confuser is visible, the same eligibility it was measured on.
struct Confuser { std::uint64_t id = 0; Eigen::Vector2f xy{0.0f, 0.0f}; Eigen::Matrix2f S = Eigen::Matrix2f::Zero(); float w = 0.5f, h = 0.5f, z0 = 0.0f, z1 = 0.0f;
                  float p = 0.0f, rho = 0.0f; };

// ★kPdMax (flagged numerical guard): P_D never reaches 1, so a miss is never infinite evidence. With the Jeffreys table it no longer
// binds on measured cells ((E + ½)/(E + 1) < 1 always); it remains the same guard the shared channels use (existence_belief.h).
inline constexpr float kPdMax = 1.0f - 1e-3f;

// The Markov detector: P(a mask | the object is there, the previous frame of this look was `prev`). prev: +1 detected, −1 missed,
// 0 = no previous frame in this look.
inline float p_det_given(float pd, int prev, float rho)
{
    if (prev > 0) return pd + rho * (1.0f - pd);
    if (prev < 0) return pd * (1.0f - rho);
    return pd;
}

struct ClassBox { float w = 0.5f, h = 0.5f, z0 = 0.0f, z1 = 0.0f; };   // class prior footprint and vertical band (room frame)

// A known piece of furniture that blocks the line of sight: its footprint corners and vertical band (z1 <= z0: height unknown ⇒ blocks
// every height, the HOLD direction), and its existence p (LS1: an occluder that exists with p hides p of what a certain one hides;
// the claims of other concepts and anything unweighted keep p = 1).
struct Occluder { std::array<Eigen::Vector2f, 4> corners; float z0 = 0.0f, z1 = 0.0f; float p = 1.0f; };

struct View
{
    Eigen::Vector2f cam{0.0f, 0.0f};   // camera optical centre, room frame
    float heading = 0.0f;              // optical axis direction (rad), room frame
    float hfov = 1.9198f;              // horizontal field of view (rad); the agent passes zed_sensor_model().hfov_rad
    // LS1: the optical centre's height (room frame). Unknown (NaN, the default) ⇒ the camera is taken level with everything and an
    // occluder hides its own band on the target (orthographic); known ⇒ its shadow on the target is projected through the camera.
    float cam_z = std::numeric_limits<float>::quiet_NaN();
    std::vector<Occluder> occluders;   // known furniture (this class's nodes + other concepts' claims)
};

// ── geometry ─────────────────────────────────────────────────────────────────────────────────────────────────────
inline bool segments_cross(const Eigen::Vector2f& a, const Eigen::Vector2f& b, const Eigen::Vector2f& c, const Eigen::Vector2f& d)
{
    const auto cr = [](const Eigen::Vector2f& u, const Eigen::Vector2f& v) { return u.x() * v.y() - u.y() * v.x(); };
    const float d1 = cr(b - a, c - a), d2 = cr(b - a, d - a), d3 = cr(d - c, a - c), d4 = cr(d - c, b - c);
    return ((d1 > 0.0f) != (d2 > 0.0f)) and ((d3 > 0.0f) != (d4 > 0.0f));
}

template <class Poly>
inline bool inside(const Poly& poly, const Eigen::Vector2f& p)
{
    bool in = false;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++)
        if (((poly[i].y() > p.y()) != (poly[j].y() > p.y()))
            and (p.x() < (poly[j].x() - poly[i].x()) * (p.y() - poly[i].y()) / (poly[j].y() - poly[i].y()) + poly[i].x()))
            in = not in;
    return in;
}

template <class Poly>
inline bool crosses(const Poly& poly, const Eigen::Vector2f& a, const Eigen::Vector2f& b)
{
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++)
        if (segments_cross(a, b, poly[j], poly[i])) return true;
    return false;
}

// The line of sight from the camera to x is blocked by a wall of the room or by a known piece of furniture whose band overlaps
// [z0, z1]. Furniture standing ON x (x inside its footprint) does not block x: an object cannot be hidden by the thing it sits in.
inline bool los_blocked(const View& v, const std::vector<Eigen::Vector2f>& poly, const Eigen::Vector2f& x, float z0, float z1)
{
    if (crosses(poly, v.cam, x)) return true;
    for (const auto& o : v.occluders)
    {
        if (o.z1 > o.z0 and z1 > z0 and not (std::max(o.z0, z0) < std::min(o.z1, z1))) continue;   // no shared height
        if (inside(o.corners, x) or inside(o.corners, v.cam)) continue;
        if (crosses(o.corners, v.cam, x)) return true;
    }
    return false;
}

// x is inside the horizontal field of view, in front of the camera, and in its line of sight (the clutter's support).
// `fwd`, `right`: the camera's axes, for a caller that asks for many points of one view.
inline bool in_view(const View& v, const Eigen::Vector2f& fwd, const Eigen::Vector2f& right, const std::vector<Eigen::Vector2f>& poly,
                    const Eigen::Vector2f& x, float z0 = 0.0f, float z1 = 0.0f)
{
    const Eigen::Vector2f rel = x - v.cam;
    const float depth = rel.dot(fwd);
    if (depth <= 0.0f) return false;
    if (std::abs(std::atan2(rel.dot(right), depth)) > 0.5f * v.hfov) return false;
    return not los_blocked(v, poly, x, z0, z1);
}
inline bool in_view(const View& v, const std::vector<Eigen::Vector2f>& poly, const Eigen::Vector2f& x, float z0 = 0.0f, float z1 = 0.0f)
{
    return in_view(v, {std::cos(v.heading), std::sin(v.heading)}, {std::sin(v.heading), -std::cos(v.heading)}, poly, x, z0, z1);
}

// The visibility of a class-prior box standing at x, in the table's two axes: the share of its horizontal angular extent inside the
// FOV (seen square-on, its yaw is unknown before detection) and its range. nullopt = not visible (behind the camera, wall, furniture).
struct Visibility { float fov = 0.0f, range = 0.0f; };
inline std::optional<Visibility> visibility(const View& v, const ClassBox& b, const std::vector<Eigen::Vector2f>& poly, const Eigen::Vector2f& x)
{
    const Eigen::Vector2f fwd{std::cos(v.heading), std::sin(v.heading)}, right{std::sin(v.heading), -std::cos(v.heading)};
    const Eigen::Vector2f rel = x - v.cam;
    const float rng = rel.norm(), depth = rel.dot(fwd);
    if (depth <= 0.0f or rng <= 0.0f) return std::nullopt;
    const float th = std::atan2(rel.dot(right), depth), ah = std::atan2(0.5f * std::max(b.w, b.h), rng);
    const float fov = std::clamp((std::min(th + ah, 0.5f * v.hfov) - std::max(th - ah, -0.5f * v.hfov)) / std::max(2.0f * ah, 1e-6f), 0.0f, 1.0f);
    if (not (fov > 0.0f) or los_blocked(v, poly, x, b.z0, b.z1)) return std::nullopt;
    return Visibility{fov, rng};
}

// ── LS1: the line of sight as a continuous VISIBLE SHARE ─────────────────────────────────────────────────────────────
// The centre-ray test above is yes/no: one ray to x, blocked by any occluder whose band overlaps the object's at all. A chair whose
// backrest shows above a table, a nightstand beside a bed, were then "invisible" (P_D = 0) while the detector kept reporting them —
// live tour6_p1: 12 of nightstand_49's 14 hits and 10 of chair_324's 24 at P_D = 0, each wasted at LR = 1, and the misses from those
// views held. The model instead: the expected share of the object's silhouette that is NOT hidden,
//     V(x) = (1/|C|) Σ_columns  (1/(z1 − z0)) ∫_{z0}^{z1}  Π_{o hides (column, z)} (1 − p_o)  dz
// — columns across the square-on extent the FOV share uses (± max(w, h)/2, perpendicular to the ray), the object's vertical band,
// and every occluder o weighted by its existence p_o (independent existences: the expected uncovered length is the integral of the
// probability that NO existing occluder covers z, so two certain occluders over the same band hide it once, never twice).
//   · an occluder o crossing the ray to a column between t_in and t_out (shares of the ray, clipped to [0, 1]) hides, on the column,
//     the heights its band [oz0, oz1] projects to through the camera: z = c + (oz − c)/t for t in [t_in, t_out], an interval whose
//     ends are reached at t_in or t_out (monotone in 1/t). Camera height c unknown ⇒ its own band (orthographic).
//   · an occluder of unknown height, or a target of unknown height, hides the whole column (the HOLD direction, as before).
//   · an occluder whose footprint contains the object's centre or the camera does not hide it (as before: an object is not hidden by
//     the thing it stands in).
//   · WALLS hide with certainty (p = 1): a column whose ray crosses the room outline is hidden. A column whose foot lies OUTSIDE the
//     room is not part of the object (the square-on extent is the yaw-free simplification; the object is in the room) and is left out
//     of the average; no column inside ⇒ V = 0.
// ★kLosColumns (flagged, a numerical RESOLUTION of the column integral, not a model constant): the silhouette's horizontal extent is
// integrated by the midpoint rule on kLosColumns columns; the vertical integral is exact (piecewise constant between band ends).
inline constexpr int kLosColumns = 5;

// The shares [t_in, t_out] of the segment a→b inside the convex quad q (Cyrus–Beck), or nullopt when it misses it.
inline std::optional<std::pair<float, float>> clip_segment(const std::array<Eigen::Vector2f, 4>& q, const Eigen::Vector2f& a,
                                                           const Eigen::Vector2f& b)
{
    float area2 = 0.0f;
    for (std::size_t i = 0, j = 3; i < 4; j = i++) area2 += q[j].x() * q[i].y() - q[i].x() * q[j].y();
    if (area2 == 0.0f) return std::nullopt;
    const float orient = area2 > 0.0f ? 1.0f : -1.0f;     // CCW: the inside is to the left of each edge
    const Eigen::Vector2f d = b - a;
    float t0 = 0.0f, t1 = 1.0f;
    for (std::size_t i = 0, j = 3; i < 4; j = i++)
    {
        const Eigen::Vector2f e = q[i] - q[j];
        const Eigen::Vector2f n{-e.y() * orient, e.x() * orient};   // inward normal
        const float num = n.dot(a - q[j]), den = n.dot(d);        // inside ⇔ num + t·den ≥ 0
        if (den == 0.0f) { if (num < 0.0f) return std::nullopt; continue; }
        const float t = -num / den;
        if (den > 0.0f) t0 = std::max(t0, t); else t1 = std::min(t1, t);
        if (t0 > t1) return std::nullopt;
    }
    return std::pair{t0, t1};
}

inline float visible_share(const View& v, const ClassBox& b, const std::vector<Eigen::Vector2f>& poly, const Eigen::Vector2f& x)
{
    const Eigen::Vector2f rel = x - v.cam;
    const float rng = rel.norm();
    if (not (rng > 0.0f)) return 0.0f;
    const Eigen::Vector2f side{-rel.y() / rng, rel.x() / rng};
    const float a = 0.5f * std::max(b.w, b.h);
    const bool band = b.z1 > b.z0, persp = std::isfinite(v.cam_z);
    // the occluders that can hide this object at all (not the one it stands in, not one the camera stands in)
    std::vector<const Occluder*> occ;
    occ.reserve(v.occluders.size());
    for (const auto& o : v.occluders)
        if (o.p > 0.0f and not inside(o.corners, x) and not inside(o.corners, v.cam)) occ.push_back(&o);

    float sum = 0.0f;
    int cols = 0;
    struct Iv { float lo, hi, keep; };   // a hidden height interval on the column, and 1 − p of the occluder that hides it
    std::vector<Iv> iv;
    std::vector<float> cuts;
    for (int k = 0; k < kLosColumns; ++k)
    {
        const float s = -1.0f + (2.0f * k + 1.0f) / kLosColumns;
        const Eigen::Vector2f p = x + (s * a) * side;
        if (not inside(poly, p)) continue;                 // not part of the object
        ++cols;
        if (crosses(poly, v.cam, p)) continue;             // a wall: hidden with certainty
        iv.clear();
        float keep_all = 1.0f;                             // an unbanded hide covers the whole column
        for (const Occluder* op : occ)
        {
            const Occluder& o = *op;
            const auto t = clip_segment(o.corners, v.cam, p);
            if (not t or not (t->second > t->first)) continue;
            if (not band or not (o.z1 > o.z0)) { keep_all *= 1.0f - std::clamp(o.p, 0.0f, 1.0f); continue; }
            float lo = o.z0, hi = o.z1;
            if (persp)
            {
                const float c = v.cam_z, ta = std::max(t->first, 1e-6f), tb = std::max(t->second, 1e-6f);
                lo = std::min(c + (o.z0 - c) / ta, c + (o.z0 - c) / tb);
                hi = std::max(c + (o.z1 - c) / ta, c + (o.z1 - c) / tb);
            }
            lo = std::max(lo, b.z0); hi = std::min(hi, b.z1);
            if (hi > lo) iv.push_back({lo, hi, 1.0f - std::clamp(o.p, 0.0f, 1.0f)});
        }
        float vis = 1.0f;                                  // the column's expected uncovered share of [z0, z1]
        if (band and not iv.empty())
        {
            cuts.assign({b.z0, b.z1});
            for (const auto& h : iv) { cuts.push_back(h.lo); cuts.push_back(h.hi); }
            std::ranges::sort(cuts);
            float acc = 0.0f;
            for (std::size_t c = 0; c + 1 < cuts.size(); ++c)
            {
                const float len = cuts[c + 1] - cuts[c];
                if (not (len > 0.0f)) continue;
                const float mid = 0.5f * (cuts[c] + cuts[c + 1]);
                float keep = 1.0f;
                for (const auto& h : iv) if (mid > h.lo and mid < h.hi) keep *= h.keep;
                acc += len * keep;
            }
            vis = acc / (b.z1 - b.z0);
        }
        sum += keep_all * vis;
    }
    return cols > 0 ? sum / static_cast<float>(cols) : 0.0f;
}

// The horizontal FOV share and range of a class-prior box at x (visibility() without its line-of-sight switch); nullopt = behind the
// camera or wholly outside the FOV.
inline std::optional<Visibility> fov_share(const View& v, const ClassBox& b, const Eigen::Vector2f& x)
{
    const Eigen::Vector2f fwd{std::cos(v.heading), std::sin(v.heading)}, right{std::sin(v.heading), -std::cos(v.heading)};
    const Eigen::Vector2f rel = x - v.cam;
    const float rng = rel.norm(), depth = rel.dot(fwd);
    if (depth <= 0.0f or rng <= 0.0f) return std::nullopt;
    const float th = std::atan2(rel.dot(right), depth), ah = std::atan2(0.5f * std::max(b.w, b.h), rng);
    const float fov = std::clamp((std::min(th + ah, 0.5f * v.hfov) - std::max(th - ah, -0.5f * v.hfov)) / std::max(2.0f * ah, 1e-6f), 0.0f, 1.0f);
    if (not (fov > 0.0f)) return std::nullopt;
    return Visibility{fov, rng};
}

// P_D at x = table(FOV share, range) × the share of the object left visible (LS1: P_D scales with the visible share, for a hit and a
// miss alike). `unoccluded` (EX1, default 1 = no image evidence): the share NOT hidden by nearer masks of other classes (the agent's
// silhouette). It and the geometric share V measure the SAME hidden region — the known furniture of another class is what draws those
// masks — so they combine as one: the larger hidden share, min(unoccluded, V) (nested hidden sets; their product would count the same
// table twice). Fully hidden ⇒ exactly 0 ⇒ LR = 1 (occlusion HOLDS).
// `frame` (step 3, default < 0 = unknown): the share of the object inside the camera FRAME from the visibility renderer
// (countable_visible_part.h frame_share: the box's real surface, both image axes, solid-angle weighted). When given it replaces the
// angular fov_share as the table's FOV covariate — the same quantity, measured on the model instead of a horizontal circle of radius
// max(w, h)/2 — and the range is the centre's distance.
inline float P_D(const Rates& r, const View& v, const ClassBox& b, const std::vector<Eigen::Vector2f>& poly, const Eigen::Vector2f& x,
                 float unoccluded = 1.0f, float frame = -1.0f)
{
    float fov = 0.0f, range = 0.0f;
    if (frame >= 0.0f)
    {
        fov = std::clamp(frame, 0.0f, 1.0f);
        range = (x - v.cam).norm();
    }
    else if (const auto vis = fov_share(v, b, x); vis) { fov = vis->fov; range = vis->range; }
    if (not (fov > 0.0f)) return 0.0f;
    const float share = std::min(std::clamp(unoccluded, 0.0f, 1.0f), visible_share(v, b, poly, x));
    if (not (share > 0.0f)) return 0.0f;
    return std::clamp(r.pd(fov, range), 0.0f, kPdMax) * share;
}

// P_D of a candidate whose position is uncertain: E_{x ~ N(x̂, P) | x in the room}[P_D(x)], 3×3 Gauss–Hermite on P's principal axes (nodes 0, ±√3σ;
// weights 2/3, 1/6, 1/6 — a quadrature, not a model term).
inline float P_D_marginal(const Rates& r, const View& v, const ClassBox& b, const std::vector<Eigen::Vector2f>& poly,
                          const Eigen::Vector2f& m, const Eigen::Matrix2f& P, float unoccluded = 1.0f, float frame = -1.0f)
{   // `frame`: rendered at the MEAN and held over the quadrature nodes (⚑ flagged: the frame share's dependence on the position spread
    // is not integrated; the range and the occlusion still are)
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(0.5f * (P + P.transpose()));
    const Eigen::Vector2f sd = es.eigenvalues().cwiseMax(0.0f).cwiseSqrt();
    const float k = std::sqrt(3.0f), wq[3] = {2.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f}, nq[3] = {0.0f, k, -k};
    // The object's centre is in the room: quadrature nodes outside the polygon carry no prior mass (the Gaussian is truncated to the
    // room and renormalised). Without this a candidate near a wall averaged in places behind the wall at P_D = 0 and under-weighted
    // its own hits (review fix round 1, the bed's under-confidence).
    float s = 0.0f, wsum = 0.0f;
    for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c)
    {
        const Eigen::Vector2f x = m + es.eigenvectors().col(0) * (nq[a] * sd(0)) + es.eigenvectors().col(1) * (nq[c] * sd(1));
        if (not inside(poly, x)) continue;
        s += wq[a] * wq[c] * P_D(r, v, b, poly, x, unoccluded, frame);
        wsum += wq[a] * wq[c];
    }
    return wsum > 0.0f ? s / wsum : P_D(r, v, b, poly, m, unoccluded, frame);
}

// The missed-detection update of a Bernoulli's POSITION (PMB: the spatial density after a miss is ∝ (1 − P_D(x)) N(x; x̂, P)):
// moment-matched on the same 3×3 Gauss–Hermite nodes, truncated to the room. Returns the miss probability E[1 − P(det | x, prev)].
// Without it a candidate whose true place is just out of view keeps being charged misses at its old mean (review fix round 1).
inline float miss_update_position(const Rates& r, const View& v, const ClassBox& b, const std::vector<Eigen::Vector2f>& poly,
                                  Eigen::Vector2f& m, Eigen::Matrix2f& P, int prev)
{
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(0.5f * (P + P.transpose()));
    const Eigen::Vector2f sd = es.eigenvalues().cwiseMax(0.0f).cwiseSqrt();
    const float k = std::sqrt(3.0f), wq[3] = {2.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f}, nq[3] = {0.0f, k, -k};
    std::array<Eigen::Vector2f, 9> xs; std::array<float, 9> wp{}, wm{};
    float sp = 0.0f, sm = 0.0f;
    int n = 0;
    for (int a = 0; a < 3; ++a) for (int c = 0; c < 3; ++c)
    {
        const Eigen::Vector2f x = m + es.eigenvectors().col(0) * (nq[a] * sd(0)) + es.eigenvectors().col(1) * (nq[c] * sd(1));
        if (not inside(poly, x)) continue;
        const float miss = 1.0f - p_det_given(P_D(r, v, b, poly, x), prev, r.rho);
        xs[n] = x; wp[n] = wq[a] * wq[c]; wm[n] = wp[n] * miss; sp += wp[n]; sm += wm[n]; ++n;
    }
    if (n == 0 or not (sp > 0.0f)) return 1.0f - p_det_given(P_D(r, v, b, poly, m), prev, r.rho);
    if (sm > 0.0f)
    {
        Eigen::Vector2f mu = Eigen::Vector2f::Zero();
        for (int i = 0; i < n; ++i) mu += (wm[i] / sm) * xs[i];
        Eigen::Matrix2f C = Eigen::Matrix2f::Zero();
        for (int i = 0; i < n; ++i) C += (wm[i] / sm) * (xs[i] - mu) * (xs[i] - mu).transpose();
        // The 9-node moments cannot represent more spread than the nodes carry; the covariance never shrinks on a miss below what the
        // nodes give, and never grows past the prior (a miss adds no position information beyond excluding the seen part).
        m = mu;
        P = C.trace() > 1e-9f ? C : P;
    }
    return sm / sp;
}

inline float gauss2(const Eigen::Vector2f& e, const Eigen::Matrix2f& S)
{
    return std::exp(-0.5f * e.dot(S.inverse() * e)) / (2.0f * static_cast<float>(M_PI) * std::sqrt(std::max(S.determinant(), 1e-12f)));
}

inline float max_sd(const Eigen::Matrix2f& S)
{
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> es(0.5f * (S + S.transpose()));
    return std::sqrt(std::max(es.eigenvalues().maxCoeff(), 1e-6f));
}

// ── the undetected intensity ─────────────────────────────────────────────────────────────────────────────────────
// ★GRID (flagged, numerical): ρ_u is piecewise constant on rectangular cells that tile the room polygon's bounding box EXACTLY, with
// side h = the class prior's short side / kRes. A cell belongs to the room when its centre is inside the polygon. Every quantity is a
// density, so h sets only the resolution (round 2 measured: /1, /3, /6 give the same calibration once the grid fits the room).
inline constexpr int kRes = 3;

class UndetectedGrid
{
public:
    // (Re)build over the room polygon. Cells already in the room keep their intensity; a cell NEW to the room (the outline grew: wall
    // bands added by refinement) takes this visit's arrival density, the class rate over the room — never 0 (review I4).
    void set_polygon(const std::vector<Eigen::Vector2f>& poly, float short_side, int res = kRes)
    {
        if (poly.size() < 3 or not (short_side > 0.0f)) { poly_ = poly; find_room_points(); return; }
        Eigen::Vector2f lo = poly[0], hi = poly[0];
        for (const auto& p : poly) { lo = lo.cwiseMin(p); hi = hi.cwiseMax(p); }
        const float h = short_side / std::max(1, res);
        const int nx = std::max(1, static_cast<int>(std::ceil((hi.x() - lo.x()) / h)));
        const int ny = std::max(1, static_cast<int>(std::ceil((hi.y() - lo.y()) / h)));
        if (poly == poly_ and nx == nx_ and ny == ny_) return;
        const auto old = *this;
        poly_ = poly; lo_ = lo; nx_ = nx; ny_ = ny;
        dx_ = (hi.x() - lo.x()) / nx; dy_ = (hi.y() - lo.y()) / ny;
        rho_.assign(static_cast<std::size_t>(nx_ * ny_), 0.0f);
        run_.assign(rho_.size(), 0);
        in_.assign(rho_.size(), 0);
        for (int i = 0; i < nx_; ++i) for (int j = 0; j < ny_; ++j)
        {
            const auto k = idx(i, j);
            const Eigen::Vector2f c = centre(i, j);
            in_[k] = inside(poly_, c) ? 1 : 0;
            if (not in_[k]) continue;
            const auto ok = old.cell_of(c);
            const bool was_in = ok and old.in_[*ok];
            rho_[k] = was_in ? old.rho_[*ok] : arrival_density_;
            if (was_in) run_[k] = old.run_[*ok];
        }
        find_room_points();
    }
    bool valid() const { return nx_ > 0 and poly_.size() >= 3; }

    // One visit: λ_new objects arrive, uniformly over the room's area (the rate's own unit is per visit).
    void arrive(float lambda_new)
    {
        const float A = area();
        if (not (A > 0.0f)) return;
        arrival_density_ = lambda_new / A;
        for (std::size_t k = 0; k < rho_.size(); ++k) if (in_[k]) rho_[k] += arrival_density_;
    }

    float density(const Eigen::Vector2f& x) const { const auto k = cell_of(x); return k ? rho_[*k] : 0.0f; }

    // A Bernoulli's PHD r·N(x̂, P) returned to ρ_u, spread over the room cells within 3σ (★truncation: the kernel beyond is < 1.2 % of
    // its peak) and renormalised there so the mass r is conserved. No room cell in reach ⇒ the mass is lost (counted by the caller).
    bool add_mass(const Eigen::Vector2f& m, const Eigen::Matrix2f& P, float r)
    {
        if (nx_ <= 0 or not (r > 0.0f)) return false;
        const Eigen::Matrix2f S = P + (dx_ * dy_ / 12.0f) * Eigen::Matrix2f::Identity();   // + the cell's own spread
        std::vector<std::pair<std::size_t, float>> w;
        float tot = 0.0f;
        for_cells_near(m, 3.0f * max_sd(S), [&](int i, int j)
        {
            const auto k = idx(i, j);
            if (not in_[k]) return;
            const float g = gauss2(centre(i, j) - m, S);
            w.push_back({k, g}); tot += g;
        });
        if (not (tot > 0.0f)) return false;
        for (const auto& [k, g] : w) rho_[k] += r * (g / tot) / (dx_ * dy_);
        return true;
    }

    // The room area in the camera's field of view and line of sight this frame (the clutter's support). ★Integrated on kViewSub ×
    // kViewSub points per cell (a quadrature): κ = λ_fa / A_view is inversely proportional to it, and close to a wall the view holds
    // only a few cells — a centre test there misjudged A_view by a factor of several (review fix round 1, the bed's under-confidence).
    static constexpr int kViewSub = 4;
    // Which points are in the room depends on the outline alone (room_points_); what the camera sees of them is asked every time.
    float view_area(const View& v) const
    {
        float A = 0.0f;
        const float a = dx_ * dy_ / (kViewSub * kViewSub);
        const Eigen::Vector2f fwd{std::cos(v.heading), std::sin(v.heading)}, right{std::sin(v.heading), -std::cos(v.heading)};
        for (const auto& x : room_points_)
            if (in_view(v, fwd, right, poly_, x)) A += a;
        return A;
    }

    // Looked and nothing new: every cell decays by the Markov detector's miss probability — (1 − P_D) on the first frame of a look,
    // (1 − P_D(1 − ρ)) on the following ones. A cell out of view — or behind furniture — keeps its intensity, and its look restarts. (PMB: the update is the same whether or not
    // a mask appeared; a mask that is a new object becomes a candidate from the DETECTED part ρ_u P_D.)
    void miss_update(const View& v, const ClassBox& b, const Rates& r)
    {
        for (int i = 0; i < nx_; ++i) for (int j = 0; j < ny_; ++j)
        {
            const auto k = idx(i, j);
            if (not in_[k]) continue;
            const float pd = P_D(r, v, b, poly_, centre(i, j));
            if (pd <= 0.0f) { run_[k] = 0; continue; }
            rho_[k] *= 1.0f - p_det_given(pd, run_[k] > 0 ? -1 : 0, r.rho);   // an undetected object was missed in the frame before
            run_[k] = 1;
        }
    }

    // D(z) = ∫ ρ_u(x) P(det | x) N(z; x, S) dx [objects / m²], the new-Bernoulli weight of Williams 2015 with the mask's position kernel
    // (P(det | x) the Markov detector's: P_D on a look's first frame, P_D(1 − ρ) after a miss)
    // integrated (S = R for a new mask; P + R when it is the recycling comparator). Cells within 3σ of z (★truncation, as above).
    float detected_density(const Eigen::Vector2f& z, const Eigen::Matrix2f& S, const View& v, const ClassBox& b, const Rates& r) const
    {
        if (nx_ <= 0) return 0.0f;
        float s = 0.0f;
        for_cells_near(z, 3.0f * max_sd(S), [&](int i, int j)
        {
            const float rho = rho_[idx(i, j)];
            if (not in_[idx(i, j)] or rho <= 0.0f) return;
            const Eigen::Vector2f x = centre(i, j);
            // an undetected object at a cell already in this look was MISSED in the frame before: the Markov detector's conditional
            s += rho * dx_ * dy_ * p_det_given(P_D(r, v, b, poly_, x), run_[idx(i, j)] > 0 ? -1 : 0, r.rho) * gauss2(z - x, S);
        });
        return s;
    }

    float total() const { float s = 0.0f; for (std::size_t k = 0; k < rho_.size(); ++k) if (in_[k]) s += rho_[k] * dx_ * dy_; return s; }
    float area() const { float A = 0.0f; for (const char c : in_) A += c ? dx_ * dy_ : 0.0f; return A; }
    const std::vector<Eigen::Vector2f>& polygon() const { return poly_; }

private:
    void find_room_points()
    {
        room_points_.clear();
        for (int i = 0; i < nx_; ++i) for (int j = 0; j < ny_; ++j)
            for (int p = 0; p < kViewSub; ++p) for (int q = 0; q < kViewSub; ++q)
            {
                const Eigen::Vector2f x = lo_ + Eigen::Vector2f((i + (p + 0.5f) / kViewSub) * dx_, (j + (q + 0.5f) / kViewSub) * dy_);
                if (inside(poly_, x)) room_points_.push_back(x);
            }
    }
    std::size_t idx(int i, int j) const { return static_cast<std::size_t>(i * ny_ + j); }
    Eigen::Vector2f centre(int i, int j) const { return lo_ + Eigen::Vector2f((i + 0.5f) * dx_, (j + 0.5f) * dy_); }
    std::optional<std::size_t> cell_of(const Eigen::Vector2f& x) const
    {
        if (nx_ <= 0) return std::nullopt;
        const int i = static_cast<int>(std::floor((x.x() - lo_.x()) / dx_)), j = static_cast<int>(std::floor((x.y() - lo_.y()) / dy_));
        if (i < 0 or j < 0 or i >= nx_ or j >= ny_) return std::nullopt;
        return idx(i, j);
    }
    template <class F> void for_cells_near(const Eigen::Vector2f& z, float rad, F&& f) const
    {
        const int i0 = std::max(0, static_cast<int>(std::floor((z.x() - rad - lo_.x()) / dx_)));
        const int i1 = std::min(nx_ - 1, static_cast<int>(std::floor((z.x() + rad - lo_.x()) / dx_)));
        const int j0 = std::max(0, static_cast<int>(std::floor((z.y() - rad - lo_.y()) / dy_)));
        const int j1 = std::min(ny_ - 1, static_cast<int>(std::floor((z.y() + rad - lo_.y()) / dy_)));
        for (int i = i0; i <= i1; ++i) for (int j = j0; j <= j1; ++j) f(i, j);
    }
    std::vector<Eigen::Vector2f> poly_;
    std::vector<Eigen::Vector2f> room_points_;   // view_area()'s points inside poly_; follows poly_ and the cells
    Eigen::Vector2f lo_{0.0f, 0.0f};
    float dx_ = 0.0f, dy_ = 0.0f;
    int nx_ = 0, ny_ = 0;
    float arrival_density_ = 0.0f;
    std::vector<float> rho_;
    std::vector<int> run_;
    std::vector<char> in_;
};

// ── candidates (Bernoulli components) ─────────────────────────────────────────────────────────────────────────────
struct Det { Eigen::Vector2f xy{0.0f, 0.0f}; float var = 0.0f; float w = 1.0f; int slice = -1; };

struct Candidate
{
    std::uint64_t id = 0;
    Eigen::Vector2f xy{0.0f, 0.0f};
    Eigen::Matrix2f P = Eigen::Matrix2f::Identity();
    float odds = 0.0f;    // r / (1 − r)
    int   hits = 0;
    float R = 0.0f;       // its masks' position variance (the spawn kernel)
    float w_last = 1.0f;  // its last mask's weight (the recycling comparator uses the spawn's own terms)
    int   run = 0;        // the previous frame of this look: +1 detected, −1 missed, 0 none (the Markov detector)
    float r() const { return odds / (1.0f + odds); }
};

struct Promotion { std::uint64_t cand_id; int det; float r; Eigen::Vector2f xy; Eigen::Matrix2f P; };

// A published node, for the masks the tracker's χ² gate left unassigned: such a mask may still be that node's (a gate is a hard cut on
// a Gaussian). It competes as an explanation with density r P_D N(z; x, P + R) beside clutter κ (review fix round 1; this is the
// association likelihood that Fable Q11 asks to replace BirthMinSepM with — the gate itself stays, flagged).
struct Known { Eigen::Vector2f xy{0.0f, 0.0f}; Eigen::Matrix2f P = Eigen::Matrix2f::Zero(); float r = 1.0f; };

struct StepResult
{
    std::vector<Promotion> promoted;   // r > ½ this frame — publish a node (★the flagged Bayes decision)
    std::vector<std::uint64_t> cand_of_det;   // per det: the candidate it fed, else the one it created (0 = none)
    std::vector<std::pair<std::uint64_t, int>> born;   // every candidate created this frame and the det that created it
    int created = 0, recycled = 0, recycle_lost = 0;
    float kappa = 0.0f, view_area = 0.0f;
};

class CandidateStore
{
public:
    // One NEW mask frame. `dets` are the masks no node explains (the tracker's unassigned, far-from-node detections). `gate` is the
    // tracker's χ² gate (Tracker.GateMahalanobis, existing). Order: candidate hits/misses and new candidates from the PRIOR ρ_u, then
    // ρ_u decays, then recycling, then the decision.
    StepResult step(const std::vector<Det>& dets, UndetectedGrid& grid, const View& v, const ClassBox& b, const Rates& r, float gate,
                    const std::vector<Known>& known = {}, const std::vector<Confuser>& confusers = {}, float dt_s = 0.0f)
    {
        StepResult out;
        out.cand_of_det.assign(dets.size(), 0);
        if (not grid.valid()) return out;
        const auto& poly = grid.polygon();
        out.view_area = grid.view_area(v);
        if (not (out.view_area > 0.0f)) return out;   // nothing in view: no evidence of any kind this frame
        out.kappa = r.lambda_fa / out.view_area;
        const float kappa = out.kappa;
        // every explanation of a mask at z that is neither a candidate nor a new object: residual clutter, a known node's own
        // detection, or a known object of another class read as this one (the class-confusion term, with its own persistence: a
        // confuser that produced a mask in the frame before produces one again at P + ρ_conf(1 − P), the same two-state chain)
        std::vector<float> pd_known;
        for (const auto& n : known) pd_known.push_back(P_D_marginal(r, v, b, poly, n.xy, n.P));
        std::vector<float> p_conf(confusers.size(), 0.0f);
        for (std::size_t i = 0; i < confusers.size(); ++i)
        {
            const auto& f = confusers[i];
            if (not visibility(v, ClassBox{f.w, f.h, f.z0, f.z1}, poly, f.xy)) { conf_prev_[f.id] = 0; continue; }   // not in view: restart
            const auto it = conf_prev_.find(f.id);
            p_conf[i] = p_det_given(f.p, it != conf_prev_.end() ? it->second : 0, r.conf_rho(f.rho, dt_s));
        }
        const auto conf_density = [&](std::size_t i, const Det& z)
        { return p_conf[i] * gauss2(z.xy - confusers[i].xy, confusers[i].S + z.var * Eigen::Matrix2f::Identity()); };
        const auto kappa_eff = [&](const Det& z)
        {
            float s = kappa;
            for (std::size_t i = 0; i < known.size(); ++i)
                s += known[i].r * pd_known[i] * gauss2(z.xy - known[i].xy, known[i].P + z.var * Eigen::Matrix2f::Identity());
            for (std::size_t i = 0; i < confusers.size(); ++i) s += conf_density(i, z);
            return s;
        };
        // the confusers' chain state for the next frame: in view, it "emitted" when some mask is more likely its than anything else's
        for (std::size_t i = 0; i < confusers.size(); ++i)
        {
            if (p_conf[i] <= 0.0f) continue;
            bool emitted = false;
            for (const auto& z : dets)
            {
                const float mine = conf_density(i, z);
                if (mine > 0.0f and mine >= 0.5f * kappa_eff(z)) { emitted = true; break; }   // ★the more probable explanation (½, as the birth)
            }
            conf_prev_[confusers[i].id] = emitted ? 1 : -1;
        }

        // greedy association det ↔ candidate by Mahalanobis on S = P + R (the tracker's rule)
        struct Pair { float m2; int d; int c; };
        std::vector<Pair> pairs;
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
            for (int c = 0; c < static_cast<int>(cands_.size()); ++c)
            {
                const Eigen::Matrix2f S = cands_[c].P + dets[d].var * Eigen::Matrix2f::Identity();
                const Eigen::Vector2f e = dets[d].xy - cands_[c].xy;
                const float m2 = e.dot(S.inverse() * e);
                if (std::isfinite(m2) and m2 <= gate) pairs.push_back({m2, d, c});
            }
        std::ranges::sort(pairs, {}, &Pair::m2);
        std::vector<char> dused(dets.size(), 0), cused(cands_.size(), 0);
        std::vector<int> hit_det(cands_.size(), -1);
        for (const auto& p : pairs)
        {
            if (dused[p.d] or cused[p.c]) continue;
            dused[p.d] = cused[p.c] = 1; hit_det[p.c] = p.d;
        }
        // existing candidates: hit or miss, each increment weighted by its run (correlated frames)
        for (std::size_t c = 0; c < cands_.size(); ++c)
        {
            auto& k = cands_[c];
            const float pd = marginal_pd_ ? P_D_marginal(r, v, b, poly, k.xy, k.P) : P_D(r, v, b, poly, k.xy);
            if (hit_det[c] >= 0)
            {
                const auto& z = dets[hit_det[c]];
                const Eigen::Matrix2f S = k.P + z.var * Eigen::Matrix2f::Identity();
                const Eigen::Vector2f e = z.xy - k.xy;
                const float w = std::clamp(z.w, 0.0f, 1.0f);
                const float pdc = p_det_given(pd, k.run, r.rho);
                k.odds *= std::max(1.0f + w * pdc * (gauss2(e, S) / kappa_eff(z) - 1.0f), 1e-12f);   // exact (review M1), Markov conditional
                k.run = 1;
                const Eigen::Matrix2f K = k.P * S.inverse();
                k.xy += K * e;
                k.P = (Eigen::Matrix2f::Identity() - K) * k.P;
                k.R = z.var; k.w_last = w;
                ++k.hits;
                out.cand_of_det[hit_det[c]] = k.id;
            }
            else if (pd > 0.0f)
            {
                k.odds *= miss_update_position(r, v, b, poly, k.xy, k.P, k.run);   // r and the position, both from the miss
                k.run = -1;
            }
            else
                k.run = 0;   // not looked at: the next look starts afresh
        }
        // masks in no candidate's gate: a new candidate or clutter
        std::vector<Candidate> born;
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
        {
            if (dused[d]) continue;
            const float w = std::clamp(dets[d].w, 0.0f, 1.0f);
            const float a = w * grid.detected_density(dets[d].xy, dets[d].var * Eigen::Matrix2f::Identity(), v, b, r);
            if (not (a > 0.0f)) continue;   // no undetected mass or not resolvable there: the mask is clutter (r = 0)
            Candidate k;
            k.id = ++next_id_; k.xy = dets[d].xy; k.P = dets[d].var * Eigen::Matrix2f::Identity();
            k.odds = a / kappa_eff(dets[d]); k.hits = 1; k.R = dets[d].var; k.w_last = w; k.run = 1;
            out.cand_of_det[d] = k.id;
            out.born.push_back({k.id, d});
            ++out.created;
            born.push_back(k);
            last_det_[k.id] = d;
        }
        for (std::size_t c = 0; c < cands_.size(); ++c) last_det_[cands_[c].id] = hit_det[c];
        // the undetected intensity: looked, decays everywhere in view
        grid.miss_update(v, b, r);
        // ★recycling (flagged): no more than the undetected intensity alone would give a mask here, with the candidate's own kernel
        // and weight — the spawn weight's own terms — so it returns to ρ_u as its PHD
        std::vector<Candidate> keep;
        for (auto& k : cands_)
        {
            const float fresh = k.w_last * grid.detected_density(k.xy, k.P + k.R * Eigen::Matrix2f::Identity(), v, b, r) / kappa;
            if (recycle_ and fresh > 0.0f and k.odds <= fresh)
            {
                if (grid.add_mass(k.xy, k.P, k.r())) ++out.recycled; else ++out.recycle_lost;
                last_det_.erase(k.id);
                continue;
            }
            keep.push_back(k);
        }
        for (auto& k : born) keep.push_back(k);
        // ★the decision (flagged): r > ½ ⇔ odds > 1 — the candidate leaves the store and becomes a node
        cands_.clear();
        for (auto& k : keep)
        {
            const int d = last_det_.contains(k.id) ? last_det_[k.id] : -1;
            if (k.odds > 1.0f and d >= 0)   // promoted only on a frame that hit it (r rises only on a hit)
            { out.promoted.push_back({k.id, d, k.r(), k.xy, k.P}); last_det_.erase(k.id); }
            else cands_.push_back(k);
        }
        return out;
    }

    // Leaving the room: return the candidates' mass to that room's intensity (review M2). Returns how many found no room cell.
    int recycle_all(UndetectedGrid& grid)
    {
        int lost = 0;
        for (const auto& k : cands_) if (not grid.add_mass(k.xy, k.P, k.r())) ++lost;
        cands_.clear(); last_det_.clear();
        return lost;
    }
    // A promotion the caller refused (outside the room, or the node could not be created): its mass goes back (review M4).
    static bool give_back(UndetectedGrid& grid, const Promotion& p) { return grid.add_mass(p.xy, p.P, p.r); }

    const std::vector<Candidate>& candidates() const { return cands_; }
    // DIAGNOSTIC only (PMB1 round 3 A/B): false evaluates a candidate's P_D at its mean instead of over its position Gaussian.
    void set_marginal_pd(bool on) { marginal_pd_ = on; }
    // DIAGNOSTIC only (review fix round 1): false keeps every candidate (no recycling).
    void set_recycling(bool on) { recycle_ = on; }

private:
    std::vector<Candidate> cands_;
    std::map<std::uint64_t, int> last_det_;
    std::uint64_t next_id_ = 0;
    bool marginal_pd_ = true;
    std::map<std::uint64_t, int> conf_prev_;   // each confuser's previous frame: +1 emitted, −1 did not, 0 not in view
    bool recycle_ = true;
};

}  // namespace rc::countable::pmb
