/*
 * parts_geometry.h — a box-part class's SOLID, laid out on θ = (cx, cy, H, w, h, yaw), from ONE manifest table
 * (shared-engine K2a; spec 2026-11-23 "beam_parts(θ)").
 *
 * The table is the class manifest's [[shape.part]] rows (fractions of the fitted w, h and of the body band [z0, H]), its back
 * panel ([prior.headboard], absolute height) and its [shape] solid key. Three consumers read it, and before K2a each had its
 * own copy of the geometry:
 *   - the camera SDF            sdf()          (was CountableBelief::sdf_box / sdf_headboard / sdf_compound);
 *   - the beam model's parts    beam_parts()   (was CountableBelief::beam_part, with its analytic J);
 *   - the existence carve       carve_parts()  (was countable_shape_parts.h carve_parts_for).
 *
 * [shape] solid says what the MODEL's solid is (the SDF and the beam parts):
 *   "box"   (default; bed, nightstand, refrigerator, hood): the whole fitted box over the body band, ∪ the back panel. The
 *           [[shape.part]] rows of such a class describe its parts for the CARVE only (legs, mattress layer, footboard),
 *           exactly as before K2a — every one of these classes is bit-identical.
 *   "parts" (toilet; chair and table in K2b/K2c): the union of the [[shape.part]] boxes, ∪ the back panel. The carve reads
 *           the same boxes, so model and carve are one geometry.
 * The carve is always the parts (or the whole box without any), ∪ the panel: what it always was.
 *
 * Local frame (as everywhere in the countable code): x across the width w, +y toward the BACK face, z from the floor;
 * local = R(−yaw)(p − c). The body band [z0, H] comes from the caller's span (countable_vertical_span.h: z0 = 0 floor-anchored,
 * H − e hanging); the part z fractions scale over that band, the panel height is absolute.
 *
 * Header-only, pure (Eigen + the textual manifest structs); the arithmetic of the "box" path is the pre-K2a code's, operation for
 * operation, so the floor classes and the hood replay bit-identically.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <vector>
#include <Eigen/Dense>
#include "beam_ray.h"                                   // rc::ai::beam::BeamPart
#include "../existence_belief/existence_belief.h"       // rc::exist::BoxPart
#include "../concept_manifest/shape_parts.h"            // rc::manifest::ShapePart

namespace rc::ai::parts
{
// The table, as a view (no copy per SDF evaluation).
struct Table
{
    std::span<const rc::manifest::ShapePart> parts;   // [[shape.part]]
    bool  solid_is_parts = false;                      // [shape] solid = "parts"
    float panel_h_m = -1.0f;                           // back panel top (m, from the floor); ≤ 0 = no panel
    float panel_t_m = 0.10f;                           // back panel thickness (m)
    // K2a-L: the class proportions' CURRENT values (the model's latent mean, or what the engine linearises at). A row whose
    // z0_ref / z1_ref names proportion k reads its boundary from q[k]; empty ⇒ every row reads its fixed fraction.
    std::span<const double> q;
    int n_q = 0;                                       // the model's proportion count (the beam parts' Jq columns); 0 ⇒ no Jq

    // K2b: a boundary on a proportion is q[k] + its fixed offset (∂/∂q_k = 1, so the beam Jq below is unchanged); without q the
    // stored z*_f already holds midpoint + offset.
    float z0_of(const rc::manifest::ShapePart& P) const { return P.z0_ref >= 0 and std::size_t(P.z0_ref) < q.size() ? float(q[std::size_t(P.z0_ref)] + double(P.z0_off)) : P.z0_f; }
    float z1_of(const rc::manifest::ShapePart& P) const { return P.z1_ref >= 0 and std::size_t(P.z1_ref) < q.size() ? float(q[std::size_t(P.z1_ref)] + double(P.z1_off)) : P.z1_f; }

    bool has_panel() const { return panel_h_m > 0.0f; }
    bool model_uses_parts() const { return solid_is_parts and not parts.empty(); }
    // The number of convex boxes in the MODEL's solid (the SDF / beam union). 1 ⇔ the solid is one convex box.
    int  n_model_boxes() const
    {
        if (not model_uses_parts()) return 1 + (has_panel() ? 1 : 0);
        return int(std::ranges::count_if(parts, [](const rc::manifest::ShapePart& P) { return not P.region; })) + (has_panel() ? 1 : 0);
    }
};

// Box SDF given the point's distances-to-face along each axis (|local| − half extent).
inline float box_sdf(float dx, float dy, float dz)
{
    const float ox = std::max(dx, 0.0f), oy = std::max(dy, 0.0f), oz = std::max(dz, 0.0f);
    const float outside = std::sqrt(ox * ox + oy * oy + oz * oz);
    const float inside  = std::min(std::max(dx, std::max(dy, dz)), 0.0f);
    return outside + inside;
}

// A point in the object's local frame.
struct Local { float lx, ly, z; };
inline Local to_local(const Eigen::Vector3f& p, float cx, float cy, float yaw)
{
    const float c = std::cos(-yaw), sn = std::sin(-yaw);
    const float px = p.x() - cx, py = p.y() - cy;
    return {px * c - py * sn, px * sn + py * c, p.z()};
}

// ── The camera SDF ────────────────────────────────────────────────────────────────────────────────────────────────────────
// The whole fitted box over the body band (Span: zc(H), half(H)).
template <class Span>
float envelope_sdf(const Local& q, float w, float h, float H, const Span& span)
{
    return box_sdf(std::abs(q.lx) - 0.5f * w, std::abs(q.ly) - 0.5f * h, std::abs(q.z - span.zc(H)) - span.half(H));
}
// The back panel: local x ∈ [−w/2, w/2], y ∈ [h/2 − t, h/2], t = min(t_panel, h), z ∈ [0, panel_h_m]. +inf without a panel.
inline float panel_sdf(const Local& q, float w, float h, const Table& T)
{
    if (not T.has_panel()) return std::numeric_limits<float>::infinity();
    const float t  = std::min(T.panel_t_m, h);
    const float yc = 0.5f * h - 0.5f * t;
    const float hz = 0.5f * T.panel_h_m;
    return box_sdf(std::abs(q.lx) - 0.5f * w, std::abs(q.ly - yc) - 0.5f * t, std::abs(q.z - hz) - hz);
}
// One [[shape.part]] row on the fitted box: centre (x_f·w, y_f·h), size (w_f·w, h_f·h), z ∈ z0 + [z0_f, z1_f]·(H − z0).
inline float part_sdf(const Local& q, const rc::manifest::ShapePart& P, float w, float h, float z0, float H, const Table& T)
{
    const float dz = H - z0;
    const float za = z0 + T.z0_of(P) * dz, zb = z0 + T.z1_of(P) * dz;
    const float zc = 0.5f * (za + zb), hz = 0.5f * (zb - za);
    const float d = box_sdf(std::abs(q.lx - P.x_f * w) - 0.5f * (P.w_f * w), std::abs(q.ly - P.y_f * h) - 0.5f * (P.h_f * h),
                            std::abs(q.z - zc) - hz);
    return P.region ? std::max(d, 0.0f) : d;   // TB1: a support region explains a point anywhere inside it (distance 0)
}
// The model solid's SDF: min over its boxes (the union).
template <class Span>
float sdf(const Eigen::Vector3f& p, float cx, float cy, float H, float w, float h, float yaw, const Table& T, const Span& span)
{
    const Local q = to_local(p, cx, cy, yaw);
    float d = std::numeric_limits<float>::infinity();
    if (T.model_uses_parts())
    {
        const float z0 = span.z0(H);
        for (const auto& P : T.parts) d = std::min(d, part_sdf(q, P, w, h, z0, H, T));
    }
    else d = envelope_sdf(q, w, h, H, span);
    return std::min(d, panel_sdf(q, w, h, T));
}

// TB1 round 2 (review N4): the SDF's ACTIVE PIECE — which box of the union is nearest (a part's index, kEnvelope or kPanel) and
// whether a region's clamp max(d, 0) binds (the point inside the region). sdf_on_piece evaluates that SAME piece at any θ, smooth
// across the union's min and the region's clamp, so a difference Jacobian taken on it never straddles those kinks; a clamped
// region piece is 0 at every θ near (its derivative is 0). sdf_on_piece(sdf_piece(...)) == sdf(...) at the θ it was taken.
struct SdfPiece { int index = 0; bool clamped = false; };
inline constexpr int kEnvelope = -1, kPanel = -2;
template <class Span>
SdfPiece sdf_piece(const Eigen::Vector3f& p, float cx, float cy, float H, float w, float h, float yaw, const Table& T, const Span& span)
{
    const Local q = to_local(p, cx, cy, yaw);
    SdfPiece best{kEnvelope, false};
    float d = std::numeric_limits<float>::infinity();
    if (T.model_uses_parts())
    {
        const float z0 = span.z0(H);
        for (std::size_t i = 0; i < T.parts.size(); ++i)
        {
            const float di = part_sdf(q, T.parts[i], w, h, z0, H, T);
            if (di < d) { d = di; best = {int(i), T.parts[i].region and di <= 0.0f}; }
        }
    }
    else d = envelope_sdf(q, w, h, H, span);
    if (panel_sdf(q, w, h, T) < d) best = {kPanel, false};
    return best;
}
template <class Span>
float sdf_on_piece(const SdfPiece& pc, const Eigen::Vector3f& p, float cx, float cy, float H, float w, float h, float yaw, const Table& T,
                   const Span& span)
{
    const Local q = to_local(p, cx, cy, yaw);
    if (pc.index == kPanel) return panel_sdf(q, w, h, T);
    if (pc.index == kEnvelope) return envelope_sdf(q, w, h, H, span);
    if (pc.clamped) return 0.0f;
    const auto& P = T.parts[std::size_t(pc.index)];
    const float dz = H - span.z0(H);
    const float za = span.z0(H) + T.z0_of(P) * dz, zb = span.z0(H) + T.z1_of(P) * dz;
    return box_sdf(std::abs(q.lx - P.x_f * w) - 0.5f * (P.w_f * w), std::abs(q.ly - P.y_f * h) - 0.5f * (P.h_f * h),
                   std::abs(q.z - 0.5f * (za + zb)) - 0.5f * (zb - za));   // unclamped: the region's outside branch, smooth
}

// The SOLID's SDF only: sdf() without the support regions (a region claims no surface a ray could stop on). For a ray marcher
// (countable_birth_seed.h), which must not stop inside a region (TB1 round 1, review I3).
template <class Span>
float solid_sdf(const Eigen::Vector3f& p, float cx, float cy, float H, float w, float h, float yaw, const Table& T, const Span& span)
{
    const Local q = to_local(p, cx, cy, yaw);
    float d = std::numeric_limits<float>::infinity();
    if (T.model_uses_parts())
    {
        const float z0 = span.z0(H);
        for (const auto& P : T.parts)
            if (not P.region) d = std::min(d, part_sdf(q, P, w, h, z0, H, T));
    }
    else d = envelope_sdf(q, w, h, H, span);
    return std::min(d, panel_sdf(q, w, h, T));
}

// ── TB1 round 2: the camera point as a RANGE along its ray (review N1) ─────────────────────────────────────────────────────
// A camera point p seen from o is the FIRST surface its ray meets. The range likelihood scores e = t_c − |p − o|, t_c the ray's
// first crossing of the model's SOLID (the envelope or the solid [[shape.part]] rows, ∪ the panel; a support region is not solid
// and stops no ray) — the LiDAR first-crossing factor's residual (lidar_ray_factor.h, for_each_first_crossing), here in closed
// form, because every solid part is a box: t_c = min over boxes of the slab entry max_k a_k (tests: the two agree). Two-sided: a
// point behind the model's surface (e < 0) and one in front of it (e > 0) pull equally, so zero-mean depth noise biases nothing.
// In the engine's point metric: e·|u_k| = the signed distance of p to the PLANE of the face the ray enters (axis k, the side
// facing the camera), negative beyond it. That is the SDF of a point near the face, and differs from it exactly where the SDF
// is blind: a point the model puts under or behind its solid (the legs under a slab grown past the seen edge, the seen edge
// itself inside an over-long slab).
// CameraFace: which box and face the ray enters at θ (−1: the ray crosses no solid). camera_face_distance evaluates that SAME
// face's plane distance at any θ — smooth in θ, so a difference Jacobian on it never straddles the kink where the entry face
// changes (review N4).
struct CameraFace { int box = -1; int axis = 0; float sgn = 1.0f; };
namespace detail
{
struct SolidBox { float bx, by, bz, hx, hy, hz; };
// The model's solid boxes in its local frame, in a fixed order (the parts' order, regions skipped, then the panel).
template <class Span, class Fn>
void for_each_solid_box(float H, float w, float h, const Table& T, const Span& span, Fn&& fn)
{
    int box = 0;
    if (T.model_uses_parts())
    {
        const float z0 = span.z0(H), dz = H - z0;
        for (const auto& P : T.parts)
        {
            if (P.region) continue;
            const float za = z0 + T.z0_of(P) * dz, zb = z0 + T.z1_of(P) * dz;
            fn(box++, SolidBox{P.x_f * w, P.y_f * h, 0.5f * (za + zb), 0.5f * P.w_f * w, 0.5f * P.h_f * h, 0.5f * (zb - za)});
        }
    }
    else fn(box++, SolidBox{0.0f, 0.0f, span.zc(H), 0.5f * w, 0.5f * h, span.half(H)});
    if (T.has_panel())
    {
        const float tp = std::min(T.panel_t_m, h), hz = 0.5f * T.panel_h_m;
        fn(box++, SolidBox{0.0f, 0.5f * h - 0.5f * tp, hz, 0.5f * w, 0.5f * tp, hz});
    }
}
}  // namespace detail

// The first solid face along the ray o → p (any range: a crossing beyond p is the model's surface behind the point), and its
// entry parameter t_c (metres along the unit ray). The camera outside every box; a box the camera sits in is skipped.
template <class Span>
CameraFace camera_face(const Eigen::Vector3f& o, const Eigen::Vector3f& p, float cx, float cy, float H, float w, float h, float yaw,
                       const Table& T, const Span& span, float* t_entry = nullptr)
{
    const Local lo = to_local(o, cx, cy, yaw), lp = to_local(p, cx, cy, yaw);
    Eigen::Vector3f u(lp.lx - lo.lx, lp.ly - lo.ly, lp.z - lo.z);
    const float rho = u.norm();
    CameraFace best;
    if (not (rho > 0.0f)) return best;
    u /= rho;
    float tbest = std::numeric_limits<float>::infinity();
    detail::for_each_solid_box(H, w, h, T, span, [&](int box, const detail::SolidBox& B)
    {
        const float oo[3] = {lo.lx - B.bx, lo.ly - B.by, lo.z - B.bz}, hh[3] = {B.hx, B.hy, B.hz};
        float t0 = -std::numeric_limits<float>::infinity(), t1 = std::numeric_limits<float>::infinity();
        int ke = -1;
        for (int k = 0; k < 3; ++k)
        {
            if (u[k] == 0.0f)
            {
                if (std::abs(oo[k]) > hh[k]) return;
                continue;
            }
            const float sg = u[k] > 0.0f ? 1.0f : -1.0f;
            const float a = (-sg * hh[k] - oo[k]) / u[k], b = (sg * hh[k] - oo[k]) / u[k];   // entry, exit on axis k
            if (a > t0) { t0 = a; ke = k; }
            t1 = std::min(t1, b);
        }
        if (ke < 0 or not (t0 < t1) or not (t0 > 0.0f)) return;   // missed, or the camera inside this box
        if (t0 < tbest) { tbest = t0; best = CameraFace{box, ke, u[ke] > 0.0f ? 1.0f : -1.0f}; }
    });
    if (t_entry) *t_entry = tbest;
    return best;
}

// The signed distance of p to the plane of face f (as camera_face returned it) at θ: sgn·(entry plane − p) along the face's axis,
// > 0 in front of the face (the camera's side), < 0 beyond it. = (t_c − |p − o|)·|n̂·u| on the face's plane.
template <class Span>
float camera_face_distance(const CameraFace& f, const Eigen::Vector3f& p, float cx, float cy, float H, float w, float h, float yaw,
                           const Table& T, const Span& span)
{
    const Local lp = to_local(p, cx, cy, yaw);
    const float q[3] = {lp.lx, lp.ly, lp.z};
    float d = std::numeric_limits<float>::quiet_NaN();
    detail::for_each_solid_box(H, w, h, T, span, [&](int box, const detail::SolidBox& B)
    {
        if (box != f.box) return;
        const float c[3] = {B.bx, B.by, B.bz}, hh[3] = {B.hx, B.hy, B.hz};
        const float plane = c[f.axis] - f.sgn * hh[f.axis];
        d = f.sgn * (plane - q[f.axis]);
    });
    return d;
}

// TB1 round 3 (review R2-1): the RANGE residual r = t_c − ρ on face f (the entry parameter of f's slab along the unit ray o → p,
// minus the measured range). Unlike camera_face_distance's (t_c − ρ)·|u_k| it is CONTINUOUS where the entry face changes: t_c is
// the max of the slab entries, and the max is continuous, so on either side of an edge the two faces give the same t_c. It is the
// ZED's own noise axis (the depth error is along the ray), the LiDAR first-crossing factor's form. Differenced with f held, its
// derivative is the derivative of t_c on the entered face.
template <class Span>
float camera_face_range(const CameraFace& f, const Eigen::Vector3f& o, const Eigen::Vector3f& p, float cx, float cy, float H, float w,
                        float h, float yaw, const Table& T, const Span& span)
{
    const Local lo = to_local(o, cx, cy, yaw), lp = to_local(p, cx, cy, yaw);
    Eigen::Vector3f u(lp.lx - lo.lx, lp.ly - lo.ly, lp.z - lo.z);
    const float rho = u.norm();
    float r = std::numeric_limits<float>::quiet_NaN();
    if (not (rho > 0.0f)) return r;
    u /= rho;
    if (u[f.axis] == 0.0f) return r;
    detail::for_each_solid_box(H, w, h, T, span, [&](int box, const detail::SolidBox& B)
    {
        if (box != f.box) return;
        const float oo[3] = {lo.lx - B.bx, lo.ly - B.by, lo.z - B.bz}, hh[3] = {B.hx, B.hy, B.hz};
        r = (-f.sgn * hh[f.axis] - oo[f.axis]) / u[f.axis] - rho;
    });
    return r;
}

// ── The beam model's parts ────────────────────────────────────────────────────────────────────────────────────────────────
// Rows of J: ∂(cx, cy, cz, yaw, hx, hy, hz)/∂θ, θ = (cx, cy, H, w, h, yaw).
// The envelope: c = (cx, cy, zc), half = (w/2, h/2, hz), (zc, hz) = (H/2, H/2) floor-anchored, (H − e/2, e/2) hanging.
template <class Span>
rc::ai::beam::BeamPart envelope_beam_part(double cx, double cy, double H, double w, double h, double yaw, const Span& span)
{
    rc::ai::beam::BeamPart P;
    P.yaw = yaw;
    P.J.setZero();
    P.c = {cx, cy, span.zc(H)};
    P.half = {0.5 * w, 0.5 * h, span.half(H)};
    P.J(0, 0) = 1.0; P.J(1, 1) = 1.0; P.J(2, 2) = span.dzc_dH(); P.J(3, 5) = 1.0; P.J(4, 3) = 0.5; P.J(5, 4) = 0.5;
    P.J(6, 2) = span.dhalf_dH();
    return P;
}
// The panel: t = min(t_panel, h), local centre y_c = h/2 − t/2, so c = (cx − sin ψ·y_c, cy + cos ψ·y_c, H_p/2), half = (w/2, t/2,
// H_p/2); while t_panel < h, ∂y_c/∂h = ½ and ∂t/∂h = 0; else (t = h) y_c = 0 and ∂(t/2)/∂h = ½ (one-sided at t_panel = h, as
// the SDF's min).
inline rc::ai::beam::BeamPart panel_beam_part(double cx, double cy, double w, double h, double yaw, const Table& T)
{
    rc::ai::beam::BeamPart P;
    P.yaw = yaw;
    P.J.setZero();
    const double t_hb = T.panel_t_m, H_hb = T.panel_h_m;
    const bool thin = t_hb < h;
    const double t = thin ? t_hb : h, yc = 0.5 * h - 0.5 * t, dyc = thin ? 0.5 : 0.0, dhalf_t = thin ? 0.0 : 0.5;
    const double c = std::cos(yaw), sn = std::sin(yaw);
    P.c = {cx - sn * yc, cy + c * yc, 0.5 * H_hb};
    P.half = {0.5 * w, 0.5 * t, 0.5 * H_hb};
    P.J(0, 0) = 1.0; P.J(0, 4) = -sn * dyc; P.J(0, 5) = -c * yc;
    P.J(1, 1) = 1.0; P.J(1, 4) =  c * dyc;  P.J(1, 5) = -sn * yc;
    P.J(3, 5) = 1.0; P.J(4, 3) = 0.5; P.J(5, 4) = dhalf_t;
    return P;
}
// A [[shape.part]] row: local centre (xc, yc) = (x_f·w, y_f·h), world centre (cx + cos ψ·xc − sin ψ·yc, cy + sin ψ·xc + cos ψ·yc);
// z band z0 + [z0_f, z1_f]·(H − z0), so zc = z0 + m·(H − z0), hz = ½(z1_f − z0_f)(H − z0), m = ½(z0_f + z1_f), with
// ∂z0/∂H = ∂zc/∂H − ∂half/∂H of the span (0 floor-anchored, 1 hanging).
// K2a-L: Jq = ∂(…)/∂q for the rows whose boundary is a proportion: z0 = zb + f₀·dz, z1 = zb + f₁·dz ⇒ ∂zc/∂q_k = ½dz·([ref₀ = k]
// + [ref₁ = k]) and ∂hz/∂q_k = ½dz·([ref₁ = k] − [ref₀ = k]) (rows 2 and 6); n_q = 0 ⇒ no Jq.
template <class Span>
rc::ai::beam::BeamPart shape_beam_part(const rc::manifest::ShapePart& S, double cx, double cy, double H, double w, double h,
                                       double yaw, const Span& span, const Table& T)
{
    rc::ai::beam::BeamPart P;
    P.yaw = yaw;
    P.J.setZero();
    const double c = std::cos(yaw), sn = std::sin(yaw);
    const double xf = S.x_f, yf = S.y_f, xc = xf * w, yc = yf * h;
    const double z0 = span.z0(H), dz = H - z0, dz0 = span.dzc_dH() - span.dhalf_dH();
    const double f0 = T.z0_of(S), f1 = T.z1_of(S);
    const double m = 0.5 * (f0 + f1), e = 0.5 * (f1 - f0);
    P.c = {cx + c * xc - sn * yc, cy + sn * xc + c * yc, z0 + m * dz};
    P.half = {0.5 * double(S.w_f) * w, 0.5 * double(S.h_f) * h, e * dz};
    P.J(0, 0) = 1.0; P.J(0, 3) = c * xf;  P.J(0, 4) = -sn * yf; P.J(0, 5) = -sn * xc - c * yc;
    P.J(1, 1) = 1.0; P.J(1, 3) = sn * xf; P.J(1, 4) =  c * yf;  P.J(1, 5) =  c * xc - sn * yc;
    P.J(2, 2) = dz0 + m * (1.0 - dz0);
    P.J(3, 5) = 1.0;
    P.J(4, 3) = 0.5 * double(S.w_f);
    P.J(5, 4) = 0.5 * double(S.h_f);
    P.J(6, 2) = e * (1.0 - dz0);
    if (T.n_q > 0)
    {
        P.Jq = Eigen::Matrix<double, 7, Eigen::Dynamic>::Zero(7, T.n_q);
        for (int k = 0; k < T.n_q; ++k)
        {
            const double a0 = S.z0_ref == k ? 1.0 : 0.0, a1 = S.z1_ref == k ? 1.0 : 0.0;
            P.Jq(2, k) = 0.5 * dz * (a0 + a1);
            P.Jq(6, k) = 0.5 * dz * (a1 - a0);
        }
    }
    return P;
}
// The model solid's convex parts, in the order the SDF takes its min: the envelope or the [[shape.part]] rows, then the panel.
template <class Span>
std::vector<rc::ai::beam::BeamPart> beam_parts(double cx, double cy, double H, double w, double h, double yaw, const Table& T,
                                               const Span& span)
{
    std::vector<rc::ai::beam::BeamPart> out;
    out.reserve(std::size_t(T.n_model_boxes()));
    if (T.model_uses_parts())
    {
        for (const auto& S : T.parts)
            if (not S.region) out.push_back(shape_beam_part(S, cx, cy, H, w, h, yaw, span, T));   // TB1: a region claims no solid
    }
    else out.push_back(envelope_beam_part(cx, cy, H, w, h, yaw, span));
    if (T.has_panel()) out.push_back(panel_beam_part(cx, cy, w, h, yaw, T));
    return out;
}

// ── The existence carve ───────────────────────────────────────────────────────────────────────────────────────────────────
// No rows ⇒ one whole-box part over [z0, H]. The panel is appended as {0, h/2 − t/2, w, t, 0, panel_h_m} (absolute height).
// z0 = the body's underside (K1): 0 floor-anchored (0 + f·(H − 0) = f·H, bit-identical), H − e hanging; the rows' z fractions
// scale over [z0, H], never over the floor → top column.
inline std::vector<rc::exist::BoxPart> carve_parts(float w, float h, float H, const Table& T, float z0 = 0.0f)
{
    std::vector<rc::exist::BoxPart> out;
    const float dz = H - z0;
    if (T.parts.empty()) out.push_back({0.0f, 0.0f, w, h, z0, H});
    for (const auto& p : T.parts)
        if (not p.region)   // TB1: a support region claims no solid: nothing to carve
            out.push_back({p.x_f * w, p.y_f * h, p.w_f * w, p.h_f * h, z0 + T.z0_of(p) * dz, z0 + T.z1_of(p) * dz});
    if (T.has_panel())
    {
        const float t = std::min(T.panel_t_m, h);
        out.push_back({0.0f, h * 0.5f - t * 0.5f, w, t, 0.0f, T.panel_h_m});
    }
    return out;
}
}  // namespace rc::ai::parts
