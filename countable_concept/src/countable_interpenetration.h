// countable_interpenetration.h — objects do not interpenetrate (NI1): the penetration depth of two unions of upright boxes and the
// estimate projection of the published pose on it. Pure geometry, header-only. The support is the room containment CW1's (countable_containment.h) with a neighbour's
// solid in place of a wall; see docs/superpowers/specs/2026-12-11-object-non-interpenetration-design.md.
//
// THE MODEL (rulings R12–R15, NI1 v3). The REAL solids do not intersect (a hard support). The recursive belief stays DATA-ONLY; the
// PUBLISHED pose is the estimate projection of the data-only state onto that support — in translation and size only, the yaw stays the
// data's (R14) — solved as one block of the joint problem against the neighbours' published solids held fixed (project(), below, with
// the full argument). Nothing here enters the GN recursion.
//
// PENETRATION. For two upright boxes the separating-axis test reduces exactly to the z-interval overlap and the 2-D test on the two
// footprints' four face normals; p is the smallest overlap over those five axes, 0 when any axis separates or touches. It is the
// shortest translation that frees the pair, continuous in every pose parameter.
//
// SOLID. The model's solid of a class (parts_geometry.h): the non-region [[shape.part]] rows when solid = "parts", else the whole
// fitted box over the body band [z0, H]; ∪ the back panel. A support region (kind = "region") claims no solid.
//
// ROUND OUTLINES (NI1 follow-up 1). A part whose manifest row says outline = "variant" (the table top) has a footprint that is a box
// for some objects of the class and a DISC for others; the size mixture states the share per type (round_frac), and
// rc::manifest::round_share turns the object's size into π_d = P(disc | w, h, H). The solid is the outline mixture's MEAN: a ROUNDED
// box, corner radius ρ = π_d·ρ_max, ρ_max = ½·min(w_part, h_part) — on the diagonal the mean of the box corner (√2·ρ_max from the
// corner circle's centre, ρ_max beyond the arc) and the disc's arc, exactly; π_d = 1 is the disc (a stadium when w ≠ h), π_d = 0
// the box, bit for bit. The penetration is EXACT: a rounded box is its inner box (half extents − ρ) ⊕ a disc of radius ρ, and two
// of them penetrate by p_SAT(inner_a, inner_b) + ρ_a + ρ_b when the inner boxes overlap, by ρ_a + ρ_b − dist(inner_a, inner_b) when
// they do not (0 when that is ≤ 0). Chosen over an octagon of boxes: an octagon is not a union of boxes at one yaw (the parts here
// all share the object's axes), a stepped union over-claims at its notches' outer corners and under-claims at the inner ones, and the
// exact form costs one rectangle–rectangle distance. Continuity: at the inner boxes' contact both branches give ρ_a + ρ_b. The
// global-minimum argument below survives: −dist = min over unit directions u of an affine function of x, so p is still a min of
// affine pieces.
//
// PER-PART SHAPE ERROR (NI1 follow-up 2). σ in ½p²/σ² is the error with which the parts' model surfaces stand for the real ones. The
// data's surface error σ_s = Model.ModelSigmaM (1 cm) is common to every part. A part whose MODEL is itself uncertain adds its own
// shape-model error: an outline-variant part is the mean of two outlines (box, disc) with P(disc) = P, so a pair's depth is the mean of
// the two variants' depths with the Bernoulli spread Var = P(1 − P)·(p_box − p_disc)² — the part's outline error AT THE CONTACT. At a
// corner the variants differ by up to (√2 − 1)·ρ_max (the box corner against the disc's arc), so a corner overlap only the box variant
// has buys a small move; along a face the two outlines coincide, p_box = p_disc, and the contact keeps σ_s alone. A pair's variance is
// σ_s² + Var_a + Var_b (each side's variant part, the other at its mean outline); every other part adds 0. Derived, not fitted.
// (Owner 12-13 asked for σ_s per PART; a part-wide constant — its corner value — was built first and measured: it softens every FACE
// contact too, and a 1.2 × 0.8 table's edge then held a straddling chair's published backrest 19.5 mm in instead of 1.9 mm. The error
// is the part's own, located where the contact is.) Evaluated at θ̂ and the neighbours' published poses, an input of the solve like
// the yaw, so every piece of F_o stays the quadratic prior plus Σ(affine)₊²/σ_i².
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numbers>
#include <utility>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <Eigen/Dense>

#include "../../common/ai_belief/foreign_box.h"
#include "../../common/ai_belief/parts_geometry.h"
#include "../../common/concept_manifest/back_panel.h"
#include "../../common/concept_manifest/size_mixture.h"

namespace rc::interp
{

// An upright box in the room frame: centre, yaw about z, half extents along its local x/y, and the z interval.
struct PartBox
{
    Eigen::Vector2d c;
    double yaw, hw, hh, z0, z1;
    double rho = 0.0;   // NI1 follow-up 1: the footprint's corner radius (0 = a box, min(hw, hh) = a disc / stadium); hw, hh stay the OUTER
                        // half extents, so the box [±hw] × [±hh] always contains the part
    double pd = 0.0;    // NI1 follow-up 2: an outline-variant part's P(disc) (0: not a variant part) — its outline error (outline_var)
};

namespace detail
{
// The distance between two DISJOINT upright rectangles in the plane (centre, yaw, half extents; zero extents allowed: a segment or a
// point): the minimum over every vertex of one to every edge of the other. Exact for convex polygons that do not intersect.
inline double point_segment(const Eigen::Vector2d& p, const Eigen::Vector2d& a, const Eigen::Vector2d& b)
{
    const Eigen::Vector2d ab = b - a;
    const double L2 = ab.squaredNorm();
    const double t = L2 > 0.0 ? std::clamp((p - a).dot(ab) / L2, 0.0, 1.0) : 0.0;   // the segment's own parameter range, not a gate
    return (p - (a + t * ab)).norm();
}
inline std::array<Eigen::Vector2d, 4> rect_corners(const Eigen::Vector2d& c, double yaw, double hw, double hh)
{
    const Eigen::Vector2d ex(std::cos(yaw), std::sin(yaw)), ey(-std::sin(yaw), std::cos(yaw));
    return {c + hw * ex + hh * ey, c - hw * ex + hh * ey, c - hw * ex - hh * ey, c + hw * ex - hh * ey};
}
inline double rect_distance(const std::array<Eigen::Vector2d, 4>& A, const std::array<Eigen::Vector2d, 4>& B)
{
    double d = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
        {
            d = std::min(d, point_segment(A[std::size_t(i)], B[std::size_t(j)], B[std::size_t((j + 1) % 4)]));
            d = std::min(d, point_segment(B[std::size_t(i)], A[std::size_t(j)], A[std::size_t((j + 1) % 4)]));
        }
    return d;
}
}  // namespace detail

// The SAT penetration DEPTH on one axis (R5): the translation that separates the two intervals, min(a1 − b0, b1 − a0) when they
// overlap, 0 otherwise. Not the intersection length: they differ when one interval contains the other.
inline double axis_depth(double a0, double a1, double b0, double b1)
{
    if (not (a1 > b0 and b1 > a0)) return 0.0;
    return std::min(a1 - b0, b1 - a0);
}

// The smallest depth over the 5 SAT axes (z and the 4 footprint face normals); 0 when any axis separates or touches. Rounded footprints
// (ρ > 0, see ROUND OUTLINES): the SAT runs on the inner boxes and the footprint depth is p_SAT + ρ_a + ρ_b when they overlap, else
// ρ_a + ρ_b − their distance. With ρ_a = ρ_b = 0 the arithmetic is the box code's, operation for operation.
inline double penetration(const PartBox& a, const PartBox& b)
{
    double p = axis_depth(a.z0, a.z1, b.z0, b.z1);
    if (not (p > 0.0)) return 0.0;
    const Eigen::Vector2d ax[2] = {{std::cos(a.yaw), std::sin(a.yaw)}, {-std::sin(a.yaw), std::cos(a.yaw)}};
    const Eigen::Vector2d bx[2] = {{std::cos(b.yaw), std::sin(b.yaw)}, {-std::sin(b.yaw), std::cos(b.yaw)}};
    const Eigen::Vector2d d = b.c - a.c;
    const double rho = a.rho + b.rho;
    const double ahw = a.hw - a.rho, ahh = a.hh - a.rho, bhw = b.hw - b.rho, bhh = b.hh - b.rho;   // the inner boxes (== outer at ρ = 0)
    double f = std::numeric_limits<double>::infinity();
    bool apart = false;
    for (const Eigen::Vector2d* axes : {ax, bx})
        for (int k = 0; k < 2; ++k)
        {
            const Eigen::Vector2d& n = axes[k];
            const double ra = ahw * std::abs(n.dot(ax[0])) + ahh * std::abs(n.dot(ax[1]));
            const double rb = bhw * std::abs(n.dot(bx[0])) + bhh * std::abs(n.dot(bx[1]));
            const double o = ra + rb - std::abs(n.dot(d));
            if (not (o > 0.0))
            {
                if (not (rho > 0.0)) return 0.0;
                apart = true;
            }
            f = std::min(f, o);
        }
    if (not apart) return std::min(p, f + rho);
    const double q = rho - detail::rect_distance(detail::rect_corners(a.c, a.yaw, ahw, ahh), detail::rect_corners(b.c, b.yaw, bhw, bhh));
    return q > 0.0 ? std::min(p, q) : 0.0;
}

// PER-PART SHAPE ERROR (see the header): the variance part x's outline uncertainty adds to the pair (x, y)'s depth — x a mixture of its
// box (ρ = 0) and its disc (ρ = ½·min extent) with P(disc) = x.pd, y at its mean outline: P(1 − P)·(p_box − p_disc)². 0 for a part
// that is not an outline variant (pd = 0) and where both outlines give the same depth (a face contact, or no contact).
inline double outline_var(const PartBox& x, const PartBox& y)
{
    if (not (x.pd > 0.0)) return 0.0;
    PartBox xb = x, xd = x;
    xb.rho = 0.0;
    xd.rho = std::min(x.hw, x.hh);
    const double dp = penetration(xb, y) - penetration(xd, y);
    return x.pd * (1.0 - x.pd) * dp * dp;
}

// The underside z0 of a body as a function of its top H (θ(2)), the countable VerticalSpan's z0(H) stated without its type (the term
// also needs it for a neighbour, which has only its published RT origin, height_m and class manifest). A body standing on a base (the
// floor, or a support top for rests_on) keeps z0 when H moves — its top stretches; a HANGING body (hood: z ∈ [H − e, H], e a class
// parameter) translates with its top. Final-review I2: every perturbation of H must re-evaluate z0, or a hanging body's H column
// stretches its top instead of moving it (∂p/∂H = 0 for a hood's underside in a box below). Implicit from a double: a fixed base,
// bit for bit the pre-I2 call.
struct ZBase
{
    double z0 = 0.0;       // the fixed underside (extent ≤ 0)
    double extent = -1.0;  // > 0: the body hangs with this vertical extent below its top
    ZBase(double fixed_z0 = 0.0) : z0(fixed_z0) {}
    static ZBase hanging(double e) { ZBase b; b.extent = e; return b; }
    double at(double H) const { return extent > 0.0 ? H - extent : z0; }
};

// The class's solid boxes at θ = (cx, cy, H, w, h, yaw) over the body band [z0, H], in the room frame.
// An outline-variant part (ROUND OUTLINES) carries the corner radius ρ = T.round_p · ½·min(its w, its h).
inline std::vector<PartBox> solid_of(const Eigen::Matrix<double, 6, 1>& theta, const rc::ai::parts::Table& T, double z0)
{
    const double cx = theta(0), cy = theta(1), H = theta(2), w = theta(3), h = theta(4), yaw = theta(5);
    const double cs = std::cos(yaw), sn = std::sin(yaw), dz = H - z0;
    auto at = [&](double lx, double ly, double sw, double sh, double zl, double zh)
    {
        return PartBox{{cx + cs * lx - sn * ly, cy + sn * lx + cs * ly}, yaw, 0.5 * sw, 0.5 * sh, zl, zh};
    };
    std::vector<PartBox> out;
    out.reserve(std::size_t(T.n_model_boxes()));
    if (T.model_uses_parts())
    {
        for (const auto& S : T.parts)
            if (not S.region)
            {
                out.push_back(at(double(S.x_f) * w, double(S.y_f) * h, double(S.w_f) * w, double(S.h_f) * h,
                                 z0 + double(T.z0_of(S)) * dz, z0 + double(T.z1_of(S)) * dz));
                if (S.outline_variant and T.round_p > 0.0)
                {
                    out.back().rho = T.round_p * std::min(out.back().hw, out.back().hh);
                    out.back().pd = T.round_p;
                }
            }
    }
    else out.push_back(at(0.0, 0.0, w, h, z0, H));
    if (T.has_panel())
    {
        const double t = std::min(double(T.panel_t_m), h);
        out.push_back(at(0.0, 0.5 * h - 0.5 * t, w, t, 0.0, double(T.panel_h_m)));
    }
    return out;
}

// ── The neighbour's solid reaches the frame (NI1 task 2) ──
// The parts table of a ForeignBox, as a view (valid while `nb` lives). Proportions q empty: a row reads its stored boundary.
// NI1 follow-ups 1–2: its outline-variant parts' disc probability (and so their corner radius and shape error) from ITS class's size
// mixture at its DATA-ONLY size (belief_size, from its data_solid) — the same function of the same numbers its own agent evaluates, so
// both sides of a pair see one outline and one pair variance, and the KKT multiplier p/σ² is the same from either side. Without a
// data_solid (a legacy agent): its published size (top z0 + H, w, h).
inline rc::ai::parts::Table table_of(const rc::ai::beam::ForeignBox& nb)
{
    rc::ai::parts::Table T;
    T.parts = nb.solid.parts; T.solid_is_parts = nb.solid.solid_is_parts;
    T.panel_h_m = nb.solid.panel_h_m; T.panel_t_m = nb.solid.panel_t_m;
    const bool data = nb.belief_size.y() > 0.0f;
    const std::array<double, 3> z = data ? std::array<double, 3>{nb.belief_size.x(), nb.belief_size.y(), nb.belief_size.z()}
                                         : std::array<double, 3>{double(nb.z0) + double(nb.H), double(nb.w), double(nb.h)};
    T.round_p = rc::manifest::round_share(nb.solid.size_mixture, z);
    return T;
}

// The neighbour's underside as a function of its top θ_nb(2) = z0 + H (final-review I2): a hanging neighbour (its RT origin the
// underside, height_m = its class extent) translates with its top, so an error in its top moves the whole body; any other keeps its
// published base z0 (the floor, or the support top it rests on) and its top error stretches it.
inline ZBase neighbour_base(const rc::ai::beam::ForeignBox& nb)
{
    return nb.solid.hangs ? ZBase::hanging(double(nb.H)) : ZBase(double(nb.z0));
}

// Whether a manifest declares [model.geometry] support = "hangs" (textual, as back_panel.h reads its block; Qt-free). A file that cannot
// be opened says false: load_neighbour_solid has already refused it.
inline bool load_hangs(const std::string& path)
{
    std::ifstream f(path);
    std::string line, block;
    while (std::getline(f, line))
    {
        const std::string_view l = rc::manifest::detail::trim(line);
        if (l.empty() or l.front() == '#') continue;
        if (l.front() == '[')
        {
            const auto e = l.find(']');
            block = std::string(rc::manifest::detail::trim(l.substr(1, e == std::string_view::npos ? std::string_view::npos : e - 1)));
            continue;
        }
        const auto eq = l.find('=');
        if (block != "model.geometry" or eq == std::string_view::npos or rc::manifest::detail::trim(l.substr(0, eq)) != "support") continue;
        const auto v = rc::manifest::detail::trim(l.substr(eq + 1));
        return v.starts_with("\"hangs\"");
    }
    return false;
}

// A class's solid table from its manifest; known = false when the manifest cannot be read (the caller logs it once per class).
inline rc::ai::beam::NeighbourSolid load_neighbour_solid(const std::string& manifest_path)
{
    rc::ai::beam::NeighbourSolid s;
    try
    {
        bool opened = false;
        const auto bp = rc::manifest::load_back_panel(manifest_path, &opened);
        if (not opened) return s;
        s.parts = rc::manifest::load_shape_parts(manifest_path);
        s.solid_is_parts = rc::manifest::load_solid_is_parts(manifest_path);
        if (bp) { s.panel_h_m = bp->height_m; s.panel_t_m = bp->thickness_m; }
        s.hangs = load_hangs(manifest_path);
        // NI1 follow-up 1: the size mixture, for its outline-variant parts' disc probability (table_of). Expanded as the class's own
        // agent expands it (the w↔h swap for a c2v class), so round_share is the same function on both sides.
        s.size_mixture = rc::manifest::expand_swap(rc::manifest::load_size_mixture(manifest_path),
                                                   rc::manifest::load_shape_symmetry(manifest_path) == rc::manifest::Symmetry::c2v);
        s.known = true;
    }
    catch (const std::exception&) { return rc::ai::beam::NeighbourSolid{}; }
    return s;
}

// Whether this object's solid is tested against that neighbour: not its own class (same-class clutter is the exclusion rule's), not one
// of its supports (it rests on them: contact is the support's, not a collision), and the neighbour's solid known.
// ⚠ M1 (final review), ONE-SIDED: the exemption is the supported object's only. A rests_on object skips its supporter (support_ids are
// ITS supports), but the supporter has no record of what rests on it and still tests the resting object, pushing its own top down
// out of the resting body's base. Latent while no live class is rests_on; the fix is a published support edge read here from the
// supporter's side (spec, open question 2).
inline bool ni_pair(const std::string& own_cls, const rc::ai::beam::ForeignBox& nb, std::span<const std::uint64_t> support_ids,
                    std::uint64_t nb_id)
{
    if (not nb.solid.known or nb.cls == own_cls) return false;
    return std::ranges::find(support_ids, nb_id) == support_ids.end();
}

// ── NI1 v3 (rulings R12–R15): the PUBLISHED pose is the ESTIMATE PROJECTION of the data-only belief ────────────────────────────────
// The recursive belief (θ̂, P) is DATA-ONLY: nothing of this file enters the GN recursion, P̄ or the move statistic. What the agent
// publishes (the RT pose, width/depth/height, the mesh) is the constrained estimate (Simon & Chia, estimate projection) of the JOINT
// state of the objects in the room, recomputed from the data-only state on every publish and never fed back into the prior:
//     joint:  min_{x_1..x_n}  Σ_o ½|x_o − x̂_o|²_{P_o⁻¹}  +  Σ_{o<o'} Σ_pairs ½ p(x_o, ŷ_o; x_o', ŷ_o')² / σ_s²                (F)
// x_o = (cx, cy, H, w, h) the TRANSLATION AND SIZE of object o, ŷ_o its yaw. R14 (owner, 12-12): THE YAW IS NOT PROJECTED — every
// object's yaw stays at its data-only value ŷ_o, an input of the problem, and the published yaw IS the data-only yaw bit for bit. The
// prior on x_o is therefore the Gaussian of the five given the yaw at its mean: precision = the 5 × 5 block of P_o⁻¹, mean x̂_o. (Why:
// with the yaw free, F's only CONVEX kinks sat in the relative yaw, and the agents' alternation stalled on them — order-dependent fixed
// points, a period-2 limit cycle under simultaneous updates, flips under an asynchronous schedule, review A-C1. With every yaw fixed
// F is, piece by piece, convex in x — see THE GLOBAL MINIMUM — and none of that exists. The cost, accepted by the owner: a pair that
// overlaps only because one of them is mis-turned stays overlapping in yaw; it is separated by translation and size alone.)
// p the SAT penetration depth of a pair of parts (below), σ_s = Model.ModelSigmaM (the surface error both solids' data carry; the
// same 0.010 m in every countable class). Each agent owns one block x_o and solves ITS block against the others' PUBLISHED poses held
// fixed (project(), below):
//     x_pub = argmin_x  ½|x − x̂|²_{(P⁻¹)₅ₓ₅}  +  Σ_nb Σ_pairs ½ p(x, ŷ; θ_nb,pub)² / σ_s²                                  (F_o)
// — one block of a block-coordinate descent on F (R13). Its stationarity is the o-th row of F's KKT system, (P_o⁻¹)₅ₓ₅(x_o − x̂_o) =
// −Σ (p/σ_s²) ∇_o p, with the SAME multiplier p/σ_s² seen from both sides of a pair, so the joint minimiser of F is a fixed point of
// the agents' solves, whichever order (Gauss–Seidel) or simultaneity (Jacobi) they run in. Linearised on one active pair (gradients
// n_o, n_o', g_o = n_oᵀP_on_o over the five): agent o moves a = s_o(p̂ − b) toward the clear side, s_o = g_o/(g_o + σ_s²), and the
// joint fixed point is a = g_o p̂ /(g_o + g_o' + σ_s²): THE SEPARATION SPLITS IN PROPORTION TO THE COVARIANCES (equal σ ⇒ equal
// shares; σ_s → 0 ⇒ g_o/(g_o + g_o')). A Gauss–Seidel round contracts by s_o·s_o' < 1, a Jacobi step by √(s_o·s_o').
// Why the neighbour is held FIXED, not profiled as R12's draft wrote: its published pose is ALREADY its own projection — profiling it
// again lets it yield twice (p̂/3 each at equal σ, still penetrating). Held fixed, the neighbour's covariance (and its front-mode
// marginal yaw std) does not enter this agent's solve at all: its share is decided by its OWN agent, with its own within-mode P.
// A neighbour whose agent does not project (a legacy agent, or NonInterpenetration off) never yields: this object then takes the
// whole separation, which is what its fixed published pose demands.
// A neighbour on the wrong quarter-turn of its front (a decided-looking mode that is not the true one) is held at THAT pose, and this
// object is pushed out of a solid that is not there (review A-I2: 12 cm in the reviewers' nightstand-beside-a-table scene, F 11.8 nats
// against 0.69 for the mode flip). Accepted under R13: the projection reads the neighbour's published pose, never its mode posterior.
//
// THE GLOBAL MINIMUM of F_o. p² = max(0, min_k o_k)² = min_k (o_k)₊² over the SAT axes k and, inside each o_k, −|n·d| = min(±n·d).
// At FIXED yaws (own and neighbour) each o_k is AFFINE in x: the radii are linear in (w, h), the centre offset d in (cx, cy) and in
// the parts' offsets (x_f·w, y_f·h), the z depth in H. So F_o is the minimum of finitely many smooth CONVEX pieces, each the quadratic
// prior plus Σ(affine)₊², and every kink is a min (concave), where no minimiser sits: a global minimiser is the minimiser of one convex
// piece, reached by Levenberg–Marquardt from any start in its basin. The starts: x̂; for every pair penetrating at x̂, its ten
// single-axis escapes (each of the 4 footprint normals and z, to either side: the translation, or the change of H, that clears that
// axis alone); then the CASCADE — at the best point so far, the ten escapes of every pair that penetrates THERE (an escape out of one
// neighbour can land in another that x̂ did not touch: review A-I1, the p_global2 iteration-131 scene), repeated while the best point
// moves. This covers every basin a chain of single-axis escapes opens; it is not a proof for many interacting pairs — it is checked
// against a brute-force multistart (interpenetration_test: projection_global, cascade_escape).
// The published pose is DISCONTINUOUS where two escapes tie (review A-I3): E = min F_o is continuous in (x̂, θ_nb) — every piece is —
// but its argmin jumps between the tied basins (1.1 m for a 0.1 mm move of a box centred over a neighbour of equal reach either side).
// That is the projection being a projection onto a non-convex set; nothing smooths it, and nothing should.
//
// REACH (which neighbours can matter). Any x with F_o(x) ≤ F_o(x̂) =: F₀ — so every candidate for the minimum — obeys ½|x − x̂|²_{P⁻¹} ≤
// F₀, hence for each coordinate |x_k − x̂_k| ≤ √(2F₀ P_kk) and for the centre |c − ĉ| ≤ √(2F₀ λ_max(P_xy)) (a marginal's Mahalanobis
// length never exceeds the joint's). The own solid at any such x lies in the disc about ĉ of radius √(2F₀ λ_max(P_xy)) + r_max, r_max
// the largest distance of a part corner from the centre at w_max = ŵ + √(2F₀ P_ww), h_max likewise (the yaw is fixed; every corner's
// local coordinates are linear in (w, h) with fixed coefficients). A neighbour none of whose boxes' circumscribed discs meet it cannot
// penetrate any candidate, so it is left out of the solve: the minimum is unchanged (a derived bound, not a range gate) — the same
// minimum, though the LM path, and so the last bits of θ_pub, may differ at rounding level (fewer residuals). F₀ is taken with
// every neighbour in; an infinite F₀ (θ̂ outside the model's support) bounds nothing, and every neighbour is kept.
//
// MEMO. x_pub is a deterministic function of (θ̂, P, the own solid table and base, σ_s, the neighbours' solids at their published
// poses); ProjectionMemo keeps the last inputs bit for bit and returns the stored answer when they recur — exact, no threshold.
struct FixedNeighbour
{
    std::vector<PartBox> boxes;   // its solid at its published pose, held fixed (its yaw an input, R14)
};
inline FixedNeighbour fixed_neighbour(const Eigen::Matrix<double, 6, 1>& theta_nb, const rc::ai::parts::Table& T, ZBase base)
{
    return {solid_of(theta_nb, T, base.at(theta_nb(2)))};
}

struct Projection
{
    Eigen::Matrix<double, 6, 1> theta = Eigen::Matrix<double, 6, 1>::Zero();   // θ_pub (== θ̂ bit for bit when no pair penetrates;
                                                                                 // its yaw θ̂'s always, R14)
    double E = 0.0;       // min F_o: ½|x_pub − x̂|²_{P⁻¹} + E_ni
    double E_ni = 0.0;    // Σ ½p²/σ_s² at θ_pub
    double p_hat = 0.0;   // the largest pair penetration at θ̂
    double p_pub = 0.0;   // the largest at θ_pub
    int pen_pairs = 0;    // pairs penetrating at θ̂
    int starts = 0;       // LM runs
    int reach_nbs = 0;    // neighbours inside the reach (the solve's)
    int rounds = 0;       // escape rounds (1 = no cascade)
    bool ok = true;       // false: P not positive definite — θ̂ returned, nothing projected
    bool memo_hit = false;   // the inputs were the memo's, bit for bit: the stored answer, no solve
    // R18: this block's SHARE and its bound on the agents' contraction. s_o = μ/(μ + σ_s²), μ = λmax(J C Jᵀ), J the depth Jacobian
    // of the pairs penetrating at θ_pub over (cx, cy, H, w, h) and C the covariance of those five given the held yaw (R14): the
    // fraction of a neighbour's move along the contact that this block's answer follows (one pair: g_o/(g_o + σ_s²), g_o = nᵀCn).
    // The agents' map then contracts by ρ = √(s_o s_o′) ≤ √s_o per round (Jacobi; Gauss–Seidel s_o s_o′ ≤ √s_o too), so ρ_bound
    // = √s_o is a bound THIS agent can state alone. 0 when nothing is projected.
    double share = 0.0;
    double rho_bound = 0.0;
    // NI1 F4: the published move's uncertainty, for the [NI] log. Δ = (θ_pub − θ̂) over (cx, cy, H, w, h), C the covariance of those five
    // given the held yaw (the projection's prior): |Δ| (m), the σ along the move √(nᵀCn), n = Δ/|Δ| (m), the move's length in that σ,
    // and each coordinate's z-score Δ_k/√C_kk. All 0 when nothing moved.
    double move_m = 0.0, move_sigma_along = 0.0, move_len_sigma = 0.0;
    std::array<double, 5> move_z{};
};

namespace detail
{
inline constexpr double kStep = 1e-6;           // central-difference step (m) of the depth: piecewise linear in (cx, cy, H, w, h), so
                                                // on a piece the difference is exact up to rounding
inline constexpr double kLmTol = 1e-10;         // LM stop: the accepted step's Mahalanobis length |Δ|_{P⁻¹} (in σ) — a solver resolution
inline constexpr int kLmIters = 200;            // LM iteration cap (a solver resolution, not a model constant)
inline constexpr int kCascadeRounds = 200;      // the cascade's round cap: each round strictly lowers F_o, so it ends by itself; this only
                                                // bounds a pathological floating-point creep (a solver resolution, not a model constant)
inline constexpr double kLmLambdaMax = 1e20;    // LM: no descent left at the floating-point resolution of the step

class Projector
{
public:
    using V6 = Eigen::Matrix<double, 6, 1>;
    using M6 = Eigen::Matrix<double, 6, 6>;
    // PER-PART SHAPE ERROR: each pair's variance is σ_s² + both parts' outline error at the contact (outline_var, at θ̂ and the neighbour's
    // published pose: an input of the solve like the yaw and P(disc)). No outline-variant part in the pair ⇒ σ_s², the pre-F2 problem.
    Projector(const V6& th_hat, const M6& Pinv, const rc::ai::parts::Table& own, ZBase own_z0, std::span<const FixedNeighbour> nbs,
              double sigma_s)
        : th_hat_(th_hat), Pinv_(Pinv), own_(own), own_z0_(own_z0), nbs_(nbs), s2_(sigma_s * sigma_s)
    {
        const auto A = solid_of(th_hat, own_, own_z0_.at(th_hat(2)));
        for (const auto& nb : nbs_)
            for (const auto& b : nb.boxes)
                for (const auto& a : A) s2v_.push_back(s2_ + outline_var(a, b) + outline_var(b, a));
    }
    // every pair's variance, in pairs()' order
    const std::vector<double>& pair_var() const { return s2v_; }

    // every (neighbour part, own part) pair's depth at θ, in a fixed order
    void pairs(const V6& th, std::vector<double>& p) const
    {
        const auto A = solid_of(th, own_, own_z0_.at(th(2)));
        p.clear();
        for (const auto& nb : nbs_)
            for (const auto& b : nb.boxes)
                for (const auto& a : A) p.push_back(penetration(a, b));
    }
    V6 diff(const V6& th) const
    {
        V6 d = th - th_hat_;
        d(5) = std::remainder(d(5), 2.0 * std::numbers::pi);
        return d;
    }
    // the model's support: positive extents and a non-empty body band (a candidate outside it has infinite energy, as SF1)
    bool in_support(const V6& th) const { return th(3) > 0.0 and th(4) > 0.0 and (own_z0_.extent > 0.0 or th(2) > own_z0_.z0); }
    double ni(const V6& th) const
    {
        std::vector<double> p;
        pairs(th, p);
        double e = 0.0;
        for (std::size_t i = 0; i < p.size(); ++i) e += 0.5 * p[i] * p[i] / s2v_[i];
        return e;
    }
    double F(const V6& th) const
    {
        if (not in_support(th)) return std::numeric_limits<double>::infinity();
        const V6 d = diff(th);
        return 0.5 * d.dot(Pinv_ * d) + ni(th);
    }
    // Levenberg–Marquardt on F_o = ½|r|², r = [P^{-½}(θ − θ̂); p_i/σ_s], Jacobian of p by central differences (p is piecewise linear in
    // (cx, cy, H, w, h)); Nielsen's λ rule. yaw_free = false pins the yaw where the start has it (the projection: R14); true lets it
    // move too (kept for the tests' brute-force comparisons of the two problems).
    std::pair<V6, double> lm(V6 th, bool yaw_free) const
    {
        double f = F(th);
        if (not std::isfinite(f)) return {th, f};
        const int nf = yaw_free ? 6 : 5;
        double lam = 1e-3, nu = 2.0;
        std::vector<double> p0, pu, pd;
        for (int it = 0; it < kLmIters; ++it)
        {
            pairs(th, p0);
            const auto m = Eigen::Index(p0.size());
            Eigen::MatrixXd Jp = Eigen::MatrixXd::Zero(m, 6);
            Eigen::VectorXd pv(m), wv(m);   // the depths and their precisions 1/σ_i²
            for (Eigen::Index i = 0; i < m; ++i) { pv(i) = p0[std::size_t(i)]; wv(i) = 1.0 / s2v_[std::size_t(i)]; }
            for (int k = 0; k < nf; ++k)
            {
                V6 up = th, dn = th;
                up(k) += kStep; dn(k) -= kStep;
                pairs(up, pu); pairs(dn, pd);
                for (Eigen::Index i = 0; i < m; ++i) Jp(i, k) = (pu[std::size_t(i)] - pd[std::size_t(i)]) / (2.0 * kStep);
            }
            const V6 d = diff(th);
            const M6 A = Pinv_ + Jp.transpose() * wv.asDiagonal() * Jp;
            const V6 g = Pinv_ * d + Jp.transpose() * wv.cwiseProduct(pv);
            const Eigen::MatrixXd Af = A.topLeftCorner(nf, nf);
            const Eigen::VectorXd gf = g.head(nf);
            Eigen::VectorXd step;
            bool accepted = false;
            for (;;)
            {
                Eigen::MatrixXd M = Af;
                M.diagonal() += lam * Af.diagonal();
                step = M.ldlt().solve(-gf);
                V6 thn = th;
                thn.head(nf) += step;
                const double fn = step.allFinite() ? F(thn) : std::numeric_limits<double>::infinity();
                if (std::isfinite(fn) and fn < f)
                {
                    const double pred = -(gf.dot(step) + 0.5 * step.dot(Af * step));
                    const double rho = pred > 0.0 ? (f - fn) / pred : 1.0;
                    lam *= std::max(1.0 / 3.0, 1.0 - std::pow(2.0 * rho - 1.0, 3));
                    nu = 2.0;
                    th = thn; f = fn; accepted = true;
                    break;
                }
                lam *= nu; nu *= 2.0;
                if (lam > kLmLambdaMax) break;
            }
            if (not accepted) break;
            if (std::sqrt(step.dot(Pinv_.topLeftCorner(nf, nf) * step)) < kLmTol) break;
        }
        return {th, f};
    }

private:
    V6 th_hat_;
    M6 Pinv_;
    const rc::ai::parts::Table& own_;
    ZBase own_z0_;
    std::span<const FixedNeighbour> nbs_;
    double s2_;
    std::vector<double> s2v_;
};

// The ten single-axis escapes of every pair of `A` (the own solid at th) and the neighbours' boxes that penetrates: each of the 4
// footprint normals and z, to either side — the translation, or the change of H, that clears that axis alone. The yaw is not touched.
inline void escapes(const Eigen::Matrix<double, 6, 1>& th, const std::vector<PartBox>& A, std::span<const FixedNeighbour> nbs,
                    std::vector<Eigen::Matrix<double, 6, 1>>& out)
{
    for (const auto& nb : nbs)
        for (const auto& b : nb.boxes)
            for (const auto& a : A)
            {
                if (not (penetration(a, b) > 0.0)) continue;
                const Eigen::Vector2d ax[2] = {{std::cos(a.yaw), std::sin(a.yaw)}, {-std::sin(a.yaw), std::cos(a.yaw)}};
                const Eigen::Vector2d bx[2] = {{std::cos(b.yaw), std::sin(b.yaw)}, {-std::sin(b.yaw), std::cos(b.yaw)}};
                const Eigen::Vector2d d = b.c - a.c;
                for (const Eigen::Vector2d& n : {ax[0], ax[1], bx[0], bx[1]})
                {
                    const double s = n.dot(d);
                    const double r = a.hw * std::abs(n.dot(ax[0])) + a.hh * std::abs(n.dot(ax[1])) + b.hw * std::abs(n.dot(bx[0])) +
                                     b.hh * std::abs(n.dot(bx[1]));
                    for (const double t : {s - r, s + r})                  // clear the axis with own on the near / the far side
                    {
                        auto st = th;
                        st(0) += t * n.x(); st(1) += t * n.y();
                        out.push_back(st);
                    }
                }
                for (const double dH : {-(a.z1 - b.z0), b.z1 - a.z0})      // clear z: own top below its underside / own base above its top
                {
                    auto st = th;
                    st(2) += dH;
                    out.push_back(st);
                }
                if (a.rho > 0.0 or b.rho > 0.0)
                {   // ROUND OUTLINES: the vertex-to-arc contact has no face normal; one more escape along the centre line, by the
                    // circumscribed radii (each rounded footprint lies inside the disc of radius |inner half diagonal| + ρ), to either side
                    const double ra = std::hypot(a.hw - a.rho, a.hh - a.rho) + a.rho, rb = std::hypot(b.hw - b.rho, b.hh - b.rho) + b.rho;
                    const double L = d.norm();
                    const Eigen::Vector2d u = L > 0.0 ? Eigen::Vector2d(d / L) : Eigen::Vector2d(1.0, 0.0);
                    for (const double t : {L - (ra + rb), L + (ra + rb)})
                    {
                        auto st = th;
                        st(0) += t * u.x(); st(1) += t * u.y();
                        out.push_back(st);
                    }
                }
            }
}

// REACH (see above): the neighbours whose solids can meet the own solid at some x with ½|x − x̂|²_{P⁻¹} ≤ F₀.
inline std::vector<FixedNeighbour> reachable(const Eigen::Matrix<double, 6, 1>& th_hat, const Eigen::Matrix<double, 6, 6>& P, double F0,
                                             const rc::ai::parts::Table& own, ZBase own_z0, std::span<const FixedNeighbour> nbs)
{
    if (not std::isfinite(F0)) return {nbs.begin(), nbs.end()};   // no bound (and ∞·0 would be NaN): keep every neighbour
    const double R2 = 2.0 * F0;
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(P.topLeftCorner<2, 2>(), Eigen::EigenvaluesOnly);
    const double dc = std::sqrt(R2 * std::max(0.0, es.eigenvalues().maxCoeff()));
    Eigen::Matrix<double, 6, 1> big = th_hat;
    big(0) = 0.0; big(1) = 0.0;
    big(3) += std::sqrt(R2 * P(3, 3));
    big(4) += std::sqrt(R2 * P(4, 4));
    double r_own = 0.0;   // the farthest point of the own solid from its centre at the largest sizes: |box centre| + its half diagonal
    for (const auto& a : solid_of(big, own, own_z0.at(big(2)))) r_own = std::max(r_own, a.c.norm() + std::hypot(a.hw, a.hh));
    const Eigen::Vector2d c(th_hat(0), th_hat(1));
    const double reach = dc + r_own;
    std::vector<FixedNeighbour> out;
    for (const auto& nb : nbs)
        if (std::ranges::any_of(nb.boxes, [&](const PartBox& b) { return (b.c - c).norm() <= reach + std::hypot(b.hw, b.hh); }))
            out.push_back(nb);
    return out;
}
}  // namespace detail

// The published pose of this object: argmin F_o (see above) against its neighbours' solids held at their published poses, the yaw at
// θ̂'s (R14). θ̂, P: the data-only belief's mean and (within-mode) covariance over (cx, cy, H, w, h, yaw). No pair penetrates at θ̂ ⇒ θ̂
// returned bit for bit.
inline Projection project(const Eigen::Matrix<double, 6, 1>& theta_hat, const Eigen::Matrix<double, 6, 6>& P,
                          const rc::ai::parts::Table& own, ZBase own_z0, std::span<const FixedNeighbour> nbs, double sigma_s)
{
    using V6 = Eigen::Matrix<double, 6, 1>;
    using M6 = Eigen::Matrix<double, 6, 6>;
    Projection out;
    out.theta = theta_hat;
    if (nbs.empty() or not (sigma_s > 0.0)) return out;
    const auto A = solid_of(theta_hat, own, own_z0.at(theta_hat(2)));
    for (const auto& nb : nbs)
        for (const auto& b : nb.boxes)
            for (const auto& a : A)
                if (const double p = penetration(a, b); p > 0.0) { ++out.pen_pairs; out.p_hat = std::max(out.p_hat, p); }
    out.p_pub = out.p_hat;
    if (out.pen_pairs == 0) return out;                                   // apart or touching: θ̂, bit for bit
    const Eigen::LLT<M6> llt(P);
    if (llt.info() != Eigen::Success or not P.allFinite()) { out.ok = false; return out; }
    const M6 Pinv = llt.solve(M6::Identity());
    const double F0 = detail::Projector(theta_hat, Pinv, own, own_z0, nbs, sigma_s).F(theta_hat);
    const std::vector<FixedNeighbour> near = detail::reachable(theta_hat, P, F0, own, own_z0, nbs);
    out.reach_nbs = int(near.size());
    const detail::Projector pr(theta_hat, Pinv, own, own_z0, near, sigma_s);
    V6 best = theta_hat;
    double fbest = F0;
    // round 1: θ̂ and the escapes of the pairs penetrating at θ̂; then the cascade: the escapes of the pairs penetrating at the best point,
    // while the best point moves (each round strictly lowers F_o; kCascadeRounds bounds the rounds as a solver resolution)
    std::vector<V6> starts{theta_hat};
    detail::escapes(theta_hat, A, near, starts);
    for (V6 base = theta_hat;;)
    {
        ++out.rounds;
        for (const auto& st : starts)
        {
            const auto r = pr.lm(st, false);
            ++out.starts;
            if (r.second < fbest) { fbest = r.second; best = r.first; }
        }
        if (best == base or out.rounds >= detail::kCascadeRounds) break;
        base = best;
        starts.clear();
        detail::escapes(base, solid_of(base, own, own_z0.at(base(2))), near, starts);
        if (starts.empty()) break;
    }
    out.theta = best;
    out.E = fbest;
    out.E_ni = pr.ni(best);
    {
        // R18: the share (see Projection::share). The depth is piecewise linear in the five non-yaw DOF, so a central difference of
        // kStep is its gradient on the piece.
        std::vector<double> p0, pu, pd;
        pr.pairs(best, p0);
        std::vector<std::size_t> act;
        for (std::size_t r = 0; r < p0.size(); ++r)
            if (p0[r] > 0.0) act.push_back(r);
        if (not act.empty())
        {
            Eigen::MatrixXd J(Eigen::Index(act.size()), 5);
            for (int k = 0; k < 5; ++k)
            {
                V6 u = best, d = best;
                u(k) += detail::kStep;
                d(k) -= detail::kStep;
                pr.pairs(u, pu);
                pr.pairs(d, pd);
                for (std::size_t i = 0; i < act.size(); ++i) J(Eigen::Index(i), k) = (pu[act[i]] - pd[act[i]]) / (2.0 * detail::kStep);
            }
            // PER-PART SHAPE ERROR: the rows whitened by each pair's σ_i, so μ is in units of the pairs' own variance (all σ_i = σ_s ⇒
            // the unwhitened μ/σ_s², the pre-F2 share)
            for (std::size_t i = 0; i < act.size(); ++i) J.row(Eigen::Index(i)) /= std::sqrt(pr.pair_var()[act[i]]);
            const Eigen::Matrix<double, 5, 5> C = P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5);
            const Eigen::MatrixXd S = J * C * J.transpose();
            const double mu = std::max(0.0, Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(S, Eigen::EigenvaluesOnly).eigenvalues().maxCoeff());
            out.share = mu / (mu + 1.0);
            out.rho_bound = std::sqrt(out.share);
        }
    }
    {
        std::vector<double> p;
        pr.pairs(best, p);
        out.p_pub = p.empty() ? 0.0 : std::ranges::max(p);
    }
    {   // F4: the move in the prior's own units
        const Eigen::Matrix<double, 5, 1> d = (best - theta_hat).head<5>();
        const double L = d.norm();
        if (L > 0.0)
        {
            const Eigen::Matrix<double, 5, 5> C = P.topLeftCorner<5, 5>() - P.block<5, 1>(0, 5) * P.block<1, 5>(5, 0) / P(5, 5);
            const Eigen::Matrix<double, 5, 1> n = d / L;
            out.move_m = L;
            out.move_sigma_along = std::sqrt(n.dot(C * n));
            out.move_len_sigma = L / out.move_sigma_along;
            for (int k = 0; k < 5; ++k) out.move_z[std::size_t(k)] = d(k) / std::sqrt(C(k, k));
        }
    }
    return out;
}

// MEMO (see above): the last inputs of project(), bit for bit, and its answer.
struct ProjectionMemo
{
    std::vector<double> key;
    Projection value;
    bool valid = false;
};
namespace detail
{
inline void memo_key(std::vector<double>& k, const Eigen::Matrix<double, 6, 1>& th, const Eigen::Matrix<double, 6, 6>& P,
                     const rc::ai::parts::Table& own, ZBase z0, std::span<const FixedNeighbour> nbs, double sigma_s)
{
    k.clear();
    k.insert(k.end(), th.data(), th.data() + 6);
    k.insert(k.end(), P.data(), P.data() + 36);
    k.push_back(sigma_s); k.push_back(z0.z0); k.push_back(z0.extent);
    // the own table: everything solid_of reads (the rows' fractions at the current proportions, the solid switch, the panel)
    k.push_back(own.model_uses_parts() ? 1.0 : 0.0);
    k.push_back(double(own.parts.size()));
    for (const auto& S : own.parts)
        for (const double v : {double(S.x_f), double(S.y_f), double(S.w_f), double(S.h_f), double(own.z0_of(S)), double(own.z1_of(S)),
                               S.region ? 1.0 : 0.0, S.outline_variant ? 1.0 : 0.0})
            k.push_back(v);
    k.push_back(own.round_p);
    k.push_back(double(own.panel_h_m)); k.push_back(double(own.panel_t_m));
    for (const auto& nb : nbs)
    {
        k.push_back(double(nb.boxes.size()));
        for (const auto& b : nb.boxes)
            for (const double v : {b.c.x(), b.c.y(), b.yaw, b.hw, b.hh, b.z0, b.z1, b.rho, b.pd}) k.push_back(v);
    }
}
}  // namespace detail
inline Projection project(const Eigen::Matrix<double, 6, 1>& theta_hat, const Eigen::Matrix<double, 6, 6>& P,
                          const rc::ai::parts::Table& own, ZBase own_z0, std::span<const FixedNeighbour> nbs, double sigma_s,
                          ProjectionMemo& memo)
{
    std::vector<double> k;
    detail::memo_key(k, theta_hat, P, own, own_z0, nbs, sigma_s);
    if (memo.valid and k == memo.key)
    {
        Projection r = memo.value;
        r.memo_hit = true;
        return r;
    }
    memo.value = project(theta_hat, P, own, own_z0, nbs, sigma_s);
    memo.key = std::move(k);
    memo.valid = true;
    return memo.value;
}

}  // namespace rc::interp
