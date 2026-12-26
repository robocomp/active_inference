#pragma once
// Step 3 (2026-12-20) — visible_part(box, camera, image, occluders): the RENDERER of the visibility layer (Fable verdict §7 step 3).
//
// It answers, for a box hypothesis θ, the one question every step-3 consumer asks: WHICH PART of the object can this frame show?
// The box's surface is rendered forward through the camera's own projection (any model: pinhole, fisheye, equirect — only
// `project` is used, never an inverse), on a quadrature grid of samples per face. Each sample carries three probabilities:
//   facing   P(its face looks toward the camera) = Φ(α / σ_yaw) for a side (α the signed angle between the face plane and the ray to
//            the face centre, σ_yaw the predicted yaw std), Φ((z_cam − z_top) / σ_H) for the top. A box is convex, so a facing face is
//            never hidden by the box itself: back-face culling is exact self-occlusion.
//   in       P(its pixel is inside the delivered image): 0 off the image; otherwise, on each border the MASK touches, the chance the
//            pixel lies past the border's raster cell, Φ((stride − d_b) / s_px), s_px the projection's pixel σ (the same cut test the
//            face term used on the cloud's extreme, now asked of the model's own surface). A border the mask does not touch cuts
//            nothing: the object visibly ends before it.
//   unocc    P(nothing known stands in front of it) = Φ((t_occ − ρ) / √(σ_occ² + σ_ρ²)) against the occluders (walls + the other
//            objects' published boxes) — the same V the mask complement uses, except that a neighbour never hides a sample that lies
//            inside it (nor when the camera does): overlapping solids compete for the space, they do not occlude each other.
//            That prior is then conditioned on the MASK along the ray (Bayes with the mask pixel error rate ε): an estimated wall or a
//            neighbour the mask visibly sees past does not censor; one that hides the end (no mask there) does.
// From the samples, what the consumers need:
//   · per face plane k ∈ {+x, −x, +y, −y}: m_k = P(the plane's position is MEASURED) = 1 − Π_j (1 − facing_j · vis_j(band_k)), over the
//     faces j whose surface reaches plane k (the face itself, its two perpendicular sides and the top), vis_j(band_k) the mean in·unocc
//     of j's samples in the grid column on plane k. A plane is measured when any surface that ends on it is seen and uncut. This is
//     the face term's (1 − cut)·seen with the cut asked of the model and occlusion added (the step-3 design's deferred v2).
//   · the predicted MASK: visible pixel area A = Σ facing·in·unocc·(projected sample area), its centroid and covariance (pixels) —
//     association's predicted centroid and spread (3d), P_D's visible fraction (existence), the canvas overlay.
//   · the samples themselves (optional), for drawing.
// STATED LIMITS. A known occluder's prior P(occluded) can be exactly 1 (a map wall 1 m in front of the sample with a 2 cm σ); the mask
// cannot overturn it, because the model has no P(the wall / the neighbour is solid along this ray) — no door or opening term for walls,
// no existence probability carried on a ForeignBox. Until it has one, the face term runs with occlusion OFF by default
// (Model.FaceOcclusion; replays 12-20: walls of the estimated polygon censored measured planes on b30 and s11). The grid (kVisGrid samples per face edge) is a numerical quadrature, not a model constant. The bottom face is never
// rendered (it stands on the floor). `in` is a pixel test per sample: a face half in the image counts half (a mean, not "any"),
// the conservative reading for the quantile-based extreme the face term inverts.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Dense>

#include "../../common/ai_belief/beam_room.h"   // rc::ai::beam::RoomSurfaces, first_room_crossing

namespace rc::vis
{
inline constexpr int kVisGrid = 8;   // NUMERICAL: quadrature samples per face edge (kVisGrid² per face)

// A door in a wall of the room outline (door_concept's node: local x along the wall, width_m, height_m, door_open_prob). The wall is
// solid at a crossing point p unless p lies in the door's span (|s| < w/2 along the wall, z < height) and the leaf is open:
// P(solid) = 1 − p_open · Φ((w/2 − |s|)/σ) · Φ((z0 + height − z)/σ). `wall` is the outline edge it stands in (nearest at staging).
struct Opening
{
    int wall = -1;
    Eigen::Vector2d c = Eigen::Vector2d::Zero(), u = Eigen::Vector2d::UnitX();   // centre and along-wall unit, room frame
    double half_w = 0.0, z0 = 0.0, height = 0.0, p_open = 0.5, sigma = 0.02;
};

struct Box   // the hypothesis θ, room frame
{
    double cx = 0.0, cy = 0.0, z0 = 0.0, H = 0.0, w = 0.0, h = 0.0, yaw = 0.0;   // w along the box x axis, h along its y axis
};

struct Camera
{
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    std::function<std::optional<Eigen::Vector3f>(const Eigen::Vector3f&)> project;   // room → (col, row, depth); nullopt off the image
    int cols = 0, rows = 0;
    double f_px = 0.0, stride_px = 1.0;
    std::array<bool, 4> touch{false, false, false, false};   // the observed mask touches: left, right, top, bottom
    std::function<double(double depth)> sigma_px;            // the projection's pixel σ at a depth (empty ⇒ the raster's stride/√12)
    std::function<double(double rho)> point_var;             // the sensor's range variance at ρ (m²); empty ⇒ 0
    const rc::ai::beam::RoomSurfaces* occluders = nullptr;   // walls + neighbours (floor off); null ⇒ nothing in front
    // the observed mask: signed px distance to it (+ inside) and its pixel error rate ε (Model.MaskPixelErrorRate). Set ⇒ a known
    // occluder's prior P(occluded) is updated by whether the mask shows the object along the sample's ray; unset ⇒ the prior alone.
    std::function<double(double col, double row)> signed_px;
    double eps = 0.0;
    const std::vector<Opening>* openings = nullptr;          // doors in occluders->walls (by wall index); null ⇒ every wall is solid
    // 2026-12-20 (Model.FaceResolved): a face band counts as measured only if it receives at least one sample,
    // P = 1 − exp(−N), N = (the band's solid angle from the camera) / (one pixel's solid angle). false ⇒ as before.
    bool resolved = false;
};

// A ranging sensor (the LiDAR) as a viewpoint: where it is and how it samples. Its rays are labelled through a Camera (the labeller).
struct Ranger
{
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    std::vector<double> ring_elev_rad;   // the ring elevations in the ROOM frame, any order
    double az_step_rad = 0.0;
};

struct Uncertainty { double sigma_yaw = 0.1, sigma_H = 0.1; };   // predicted stds (posterior quantities)

enum Face : int { kPX = 0, kNX = 1, kPY = 2, kNY = 3, kTop = 4 };

struct Sample { Eigen::Vector2d px = Eigen::Vector2d::Zero(); double depth = 0.0, weight = 0.0; int face = 0; bool on_image = false; };

struct VisiblePart
{
    std::array<double, 5> facing{};      // per face (kPX..kTop)
    std::array<double, 5> in_image{};    // per face: mean P(in) over its samples
    std::array<double, 5> unoccluded{};  // per face: mean P(unoccluded) over its samples (on the image)
    std::array<double, 4> measured{};    // per face PLANE (kPX..kNY): m_k
    std::array<double, 4> top_share{};   // per plane: the top face's share of its measurement, 0 when nothing measures it
    // (ranger overload only; 0 for the camera, whose pixel σ is not projected: limit L5) per plane k: the sample spacing ACROSS the
    // edge that ends at the plane, projected on the surface that ends there (amendment A1): sqrt(Σ_j w_jk · s_jk²),
    // s_jk = ρ_jk · Δang_j / max(|sin β_jk|, 1e-6), Δang_j = the local ring gap (top) / the azimuth step (a vertical face), ρ and β
    // (the angle between the ray and face j's plane) at the band's centre, w_jk = face j's normalised share of plane k's measurement.
    std::array<double, 4> across_spacing_m{};
    double area_px = 0.0;                // predicted visible mask area (px²)
    double area_px_uncut = 0.0;          // the same with every sample in the image and unoccluded (facing only, on-image samples only)
    // the share of the object's visible surface INSIDE the frame (in-image only, occlusion excluded), solid-angle weighted over every
    // facing sample on or off the image: P_D's field-of-view share (existence). With touch all four borders it is the frame's cut.
    double frame_share = 0.0;
    Eigen::Vector2d centroid_px = Eigen::Vector2d::Zero();
    Eigen::Matrix2d cov_px = Eigen::Matrix2d::Zero();
    // the same mask's centroid on the ROOM plane (x, y of the visible surface, pixel-area weighted — what a mask's point-cloud
    // centroid measures) and the variance of that prediction from the visibility being uncertain (see the end of visible_part):
    // association's predicted detection (3d)
    Eigen::Vector2d centroid_xy = Eigen::Vector2d::Zero();
    Eigen::Matrix2d centroid_xy_var = Eigen::Matrix2d::Zero();
    std::vector<Sample> samples;         // filled only when asked
};

inline double vis_Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// x inside a neighbour's solid (its footprint, and its vertical band)
inline bool inside_box(const rc::ai::beam::ForeignBox& nb, const Eigen::Vector3d& x)
{
    const double c = std::cos(double(nb.yaw)), s = std::sin(double(nb.yaw));
    const double dx = x.x() - double(nb.c.x()), dy = x.y() - double(nb.c.y());
    return std::abs(c * dx + s * dy) <= 0.5 * double(nb.w) and std::abs(-s * dx + c * dy) <= 0.5 * double(nb.h)
           and x.z() >= double(nb.z0) and x.z() <= double(nb.z0) + double(nb.H);
}

namespace detail
{
// the local ring gap of a SORTED elevation table at `el`: half the distance between the two neighbours of the nearest ring; at either
// end of the table the single adjacent gap (a one-ring table has no gap: 0)
inline double local_gap(const std::vector<double>& e, double el)
{
    if (e.size() < 2) return 0.0;
    std::size_t i = std::size_t(std::lower_bound(e.begin(), e.end(), el) - e.begin());
    if (i > 0 and (i == e.size() or std::abs(e[i - 1] - el) <= std::abs(e[i] - el))) --i;
    if (i == 0) return e[1] - e[0];
    if (i + 1 == e.size()) return e[i] - e[i - 1];
    return 0.5 * (e[i + 1] - e[i - 1]);
}
inline std::vector<double> sorted_rings(const Ranger& r) { auto e = r.ring_elev_rad; std::sort(e.begin(), e.end()); return e; }
// ω/Ω with Ω → 0 meaning "every sample resolves" (infinite count); NUMERICAL: avoids 0/0
inline double count_ratio(double omega, double per_sample) { return per_sample > 0.0 ? omega / per_sample : std::numeric_limits<double>::infinity(); }
}  // namespace detail

// the solid angle of one ray of the ranger at an elevation: azimuth step × the local ring gap
inline double ray_solid_angle(const Ranger& r, double elev_rad)
{
    return r.az_step_rad * detail::local_gap(detail::sorted_rings(r), elev_rad);
}

// the solid angle of one image sample (pixel stride)
inline double pixel_solid_angle(const Camera& c)
{
    const double t = c.f_px > 0.0 ? c.stride_px / c.f_px : 0.0;
    return t * t;
}

namespace detail
{
// the shared core: `r` null ⇒ the camera is the viewpoint and the labeller (the original renderer); else the ranger is the viewpoint
// (facing, field of view, resolution) and `cam` only labels the samples (in-image · uncut · unoccluded)
inline VisiblePart render(const Box& b, const Camera& cam, const Ranger* r, const Uncertainty& u, bool keep_samples)
{
    VisiblePart out;
    const Eigen::Vector3d vo = r ? r->origin : cam.origin;   // the viewpoint
    const std::vector<double> rings = r ? sorted_rings(*r) : std::vector<double>{};
    const double ray_az = r ? r->az_step_rad : 0.0;
    const double c = std::cos(b.yaw), s = std::sin(b.yaw);
    const Eigen::Vector3d ex(c, s, 0.0), ey(-s, c, 0.0), ez = Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d ctr(b.cx, b.cy, b.z0 + 0.5 * b.H);
    const std::array<double, 3> half{0.5 * b.w, 0.5 * b.h, 0.5 * b.H};
    // face k: outward normal n, in-plane axes (a, bb) with half extents (ha, hb); the plane index of each in-plane axis's ends
    struct F { Eigen::Vector3d n, a, bb; double off, ha, hb; int plane_a_lo, plane_a_hi, plane_b_lo, plane_b_hi; };
    // planes: kPX (+ex), kNX (−ex), kPY (+ey), kNY (−ey); −1 = a top/bottom edge (no vertical plane)
    const std::array<F, 5> faces{{
        {ex, ey, ez, half[0], half[1], half[2], kNY, kPY, -1, -1},
        {-ex, ey, ez, half[0], half[1], half[2], kNY, kPY, -1, -1},
        {ey, ex, ez, half[1], half[0], half[2], kNX, kPX, -1, -1},
        {-ey, ex, ez, half[1], half[0], half[2], kNX, kPX, -1, -1},
        {ez, ex, ey, half[2], half[0], half[1], kNX, kPX, kNY, kPY},
    }};
    // band_vis[j][k]: Σ in·unocc and the count over face j's samples in the grid column on plane k (j == k: the whole face)
    std::array<std::array<double, 4>, 5> band_sum{}, band_n{};
    // Amendment A2 (the samples are a LATTICE): per band (face j, plane k) the span its samples cover on the two lattice axes, from the
    // viewpoint — ranger: elevation and azimuth; camera (resolved): row and column, in px — each sample counting its own patch's extent.
    // Also the mean sample position (the band's centre, for A1).
    struct BandGeo
    {
        double n = 0.0, n_px = 0.0;
        Eigen::Vector3d sx = Eigen::Vector3d::Zero();
        double a_lo = std::numeric_limits<double>::infinity(), a_hi = -std::numeric_limits<double>::infinity();   // elevation | row
        double b_lo = std::numeric_limits<double>::infinity(), b_hi = -std::numeric_limits<double>::infinity();   // azimuth (about the face centre's) | column
    };
    std::array<std::array<BandGeo, 4>, 5> bg{};
    double W = 0.0, Wu = 0.0, Om = 0.0, Om_in = 0.0;
    Eigen::Vector2d m1 = Eigen::Vector2d::Zero();
    Eigen::Matrix2d m2 = Eigen::Matrix2d::Zero();
    Eigen::Vector2d mx = Eigen::Vector2d::Zero();
    struct Acc { Eigen::Vector2d x; double a, q; int face; };   // a sample's plan point, facing-free area weight, P(in·unocc)
    std::vector<Acc> acc;
    acc.reserve(5 * kVisGrid * kVisGrid);
    for (int j = 0; j < 5; ++j)
    {
        const F& f = faces[std::size_t(j)];
        const Eigen::Vector3d fc = ctr + f.off * f.n;
        const Eigen::Vector3d tocam = vo - fc;
        const double tn = tocam.norm();
        double facing;
        if (j == kTop) facing = vis_Phi((vo.z() - (b.z0 + b.H)) / std::max(1e-4, u.sigma_H));
        else
        {   // the signed angle between the face plane and the ray, horizontal (the yaw is what rotates a side away)
            const Eigen::Vector2d t2 = tocam.head<2>();
            const double t2n = t2.norm();
            const double alpha = t2n > 0.0 ? std::asin(std::clamp(f.n.head<2>().dot(t2 / t2n), -1.0, 1.0)) : 0.0;
            facing = vis_Phi(alpha / std::max(1e-4, u.sigma_yaw));
        }
        out.facing[std::size_t(j)] = facing;
        const double A = (2.0 * f.ha / kVisGrid) * (2.0 * f.hb / kVisGrid);   // a sample's surface area
        double sin_ = 0.0, sun = 0.0, nin = 0.0;
        for (int ia = 0; ia < kVisGrid; ++ia)
            for (int ib = 0; ib < kVisGrid; ++ib)
            {
                const double ua = -1.0 + (2.0 * ia + 1.0) / kVisGrid, ub = -1.0 + (2.0 * ib + 1.0) / kVisGrid;
                const Eigen::Vector3d x = fc + ua * f.ha * f.a + ub * f.hb * f.bb;
                const Eigen::Vector3d d = x - cam.origin;
                const double rho = d.norm();
                double pin = 0.0, pun = 1.0, area_px = 0.0;
                Sample smp; smp.face = j;
                const auto uv = (cam.project and rho > 0.0) ? cam.project(x.cast<float>()) : std::nullopt;
                if (uv and (*uv)(2) > 0.0f)
                {
                    const double col = (*uv)(0), row = (*uv)(1), depth = (*uv)(2);
                    smp.px = {col, row}; smp.depth = depth; smp.on_image = true;
                    const double spx = cam.sigma_px ? cam.sigma_px(depth) : cam.stride_px / std::sqrt(12.0);
                    const double dist[4] = {col, double(cam.cols) - 1.0 - col, row, double(cam.rows) - 1.0 - row};
                    pin = 1.0;
                    for (int bd = 0; bd < 4; ++bd)
                        if (cam.touch[std::size_t(bd)]) pin *= 1.0 - vis_Phi((cam.stride_px - dist[bd]) / std::max(1e-3, spx));
                    if (cam.occluders)
                    {
                        const double vx = cam.point_var ? cam.point_var(rho) : 0.0;
                        const double rmax = rho + 10.0 * std::sqrt(vx) + 1.0;
                        const Eigen::Vector3d uu = d / rho;
                        // P(nothing in front) = Π over every surface the ray crosses of (1 − P(solid there)·P(it is in front of x)):
                        // a ray through an open door can still be stopped by the wall behind it, so not only the first crossing counts
                        const auto hide = [&](double t, double sigma_r, double p_solid)
                        { pun *= 1.0 - p_solid * vis_Phi((rho - t) / std::max(1e-4, std::sqrt(sigma_r * sigma_r + vx))); };
                        const auto& walls = cam.occluders->walls;
                        for (std::size_t wi = 0; wi < walls.size(); ++wi)
                        {
                            const auto& w = walls[wi];
                            const Eigen::Vector2d e = w.b - w.a, dd = uu.head<2>();
                            const double den = dd.x() * e.y() - dd.y() * e.x();
                            if (den == 0.0) continue;
                            const Eigen::Vector2d q = w.a - cam.origin.head<2>();
                            const double t = (q.x() * e.y() - q.y() * e.x()) / den, sg = (q.x() * dd.y() - q.y() * dd.x()) / den;
                            if (not (t > 0.0 and t <= rmax and sg >= 0.0 and sg <= 1.0)) continue;
                            const double sigma_r = w.sigma / (std::abs(den) / e.norm());
                            double p_solid = 1.0;
                            if (cam.openings)
                            {
                                const Eigen::Vector3d pc = cam.origin + t * uu;
                                for (const auto& op : *cam.openings)
                                {
                                    if (op.wall != int(wi)) continue;
                                    const double s_al = std::abs((pc.head<2>() - op.c).dot(op.u));
                                    const double in_span = vis_Phi((op.half_w - s_al) / std::max(1e-4, op.sigma))
                                                         * vis_Phi((op.z0 + op.height - pc.z()) / std::max(1e-4, op.sigma));
                                    p_solid *= 1.0 - op.p_open * in_span;
                                }
                            }
                            hide(t, sigma_r, p_solid);
                        }
                        // a neighbour hides x only if x is not inside it, nor the camera: two solids do not overlap, so a neighbour that
                        // contains part of this hypothesis competes for the same space (a duplicate fragment) rather than standing in
                        // front of it — the existence layer's rule (countable_pmb.h: "not the one it stands in, not one the camera
                        // stands in"), asked per surface sample. (The floor is never an occluder here: the complement stages it off.)
                        for (const auto& nb : cam.occluders->neighbours)
                        {
                            if (not rc::ai::beam::usable(nb) or inside_box(nb, x) or inside_box(nb, cam.origin)) continue;
                            const auto bx = rc::ai::beam::first_box_crossing(nb, cam.origin, uu, rmax);
                            if (std::isfinite(bx.t)) hide(bx.t, bx.sigma_r, 1.0);
                        }
                        // the posterior given the mask: an object pixel along the ray says the object is seen there (a map wall or a
                        // neighbour in front would have given its own pixel, an object label only at the error rate ε); a pixel off
                        // the mask says the reverse. P(in mask) is soft, Φ(signed_px / σ_px). No known occluder (pun = 1) ⇒ unchanged.
                        if (pun < 1.0 and cam.signed_px and cam.eps > 0.0 and cam.eps < 0.5)
                        {
                            const double pm = vis_Phi(cam.signed_px(col, row) / std::max(1e-3, spx));
                            const double l_vis = (1.0 - cam.eps) * pm + cam.eps * (1.0 - pm);
                            const double l_occ = cam.eps * pm + (1.0 - cam.eps) * (1.0 - pm);
                            pun = pun * l_vis / std::max(1e-300, pun * l_vis + (1.0 - pun) * l_occ);
                        }
                    }
                    // the sample's projected area: |∂uv/∂a × ∂uv/∂b|·(patch extents), by finite differences of the camera's own
                    // projection (exact for any model to O(δ²); a pinhole's f²A·cos/ρ² holds only on the optical axis). The step is
                    // a quarter patch: NUMERICAL.
                    const double da = 0.25 * (2.0 * f.ha / kVisGrid), db = 0.25 * (2.0 * f.hb / kVisGrid);
                    const auto ua_ = da > 0.0 ? cam.project((x + da * f.a).cast<float>()) : std::nullopt;
                    const auto ub_ = db > 0.0 ? cam.project((x + db * f.bb).cast<float>()) : std::nullopt;
                    if (ua_ and ub_)
                    {
                        const Eigen::Vector2d ga = ((*ua_).head<2>().cast<double>() - smp.px) / da, gb = ((*ub_).head<2>().cast<double>() - smp.px) / db;
                        area_px = std::abs(ga.x() * gb.y() - ga.y() * gb.x()) * A;
                    }
                    else
                    {   // at the image edge: the pinhole on-axis form (the sample's own pixel is still on the image)
                        const double cosi = std::abs(f.n.dot(d / rho));
                        area_px = cam.f_px * cam.f_px * A * cosi / (rho * rho);
                    }
                    const double wgt = facing * pin * pun * area_px;
                    W += wgt; Wu += facing * area_px;
                    m1 += wgt * smp.px;
                    m2 += wgt * smp.px * smp.px.transpose();
                    mx += wgt * x.head<2>();
                    acc.push_back({x.head<2>(), area_px, pin * pun, j});
                    smp.weight = wgt;
                    sun += pun; nin += 1.0;
                }
                const Eigen::Vector3d dv = x - vo;      // from the viewpoint (the camera's own d when there is no ranger)
                const double rho_v = dv.norm();
                const double omega = rho_v > 0.0 ? A * std::abs(f.n.dot(dv / rho_v)) / (rho_v * rho_v) : 0.0;
                double in_field = 1.0;   // the ranger's vertical field
                // the sample's lattice coordinates (centre and its patch's own extent on each axis; the patch is a parallelogram, whose
                // bounding extent is the sum of its two edge vectors' extents)
                bool g_ok = false;
                double g_a = 0.0, g_ea = 0.0, g_b = 0.0, g_eb = 0.0;
                const double pa = f.ha / kVisGrid, pb = f.hb / kVisGrid;   // half a patch along (a, bb)
                if (r)
                {
                    const double el = rho_v > 0.0 ? std::asin(std::clamp(dv.z() / rho_v, -1.0, 1.0)) : 0.0;
                    const double gap = local_gap(rings, el);
                    const double sg = std::max(1e-6, gap / std::sqrt(12.0));   // NUMERICAL: a one-ring table has no gap
                    in_field = rho_v > 0.0 and not rings.empty()
                             ? vis_Phi((el - rings.front()) / sg) * vis_Phi((rings.back() - el) / sg) : 0.0;
                    if (rho_v > 0.0)
                    {
                        const auto elv = [&](const Eigen::Vector3d& p) { const Eigen::Vector3d q = p - vo; return std::asin(std::clamp(q.z() / q.norm(), -1.0, 1.0)); };
                        const auto azv = [&](const Eigen::Vector3d& p)
                        {   // about the face centre's azimuth, wrapped to (−π, π]: a band across ±π stays contiguous
                            const Eigen::Vector3d q = p - vo;
                            double d = std::atan2(q.y(), q.x()) - std::atan2(-tocam.y(), -tocam.x());
                            return std::remainder(d, 2.0 * M_PI);
                        };
                        g_a = el; g_b = azv(x);
                        g_ea = std::abs(elv(x + pa * f.a) - elv(x - pa * f.a)) + std::abs(elv(x + pb * f.bb) - elv(x - pb * f.bb));
                        g_eb = std::abs(azv(x + pa * f.a) - azv(x - pa * f.a)) + std::abs(azv(x + pb * f.bb) - azv(x - pb * f.bb));
                        g_ok = true;
                    }
                }
                else if (cam.resolved and cam.project and smp.on_image)
                {
                    const auto px = [&](const Eigen::Vector3d& p) { return cam.project(p.cast<float>()); };
                    const auto d1 = [&](const Eigen::Vector3d& dp, int axis) -> double
                    {   // the extent of the patch edge dp along image axis (0 col, 1 row); 0 where the projection fails
                        const auto u0 = px(x - dp), u1 = px(x + dp);
                        return (u0 and u1) ? std::abs(double((*u1)(axis)) - double((*u0)(axis))) : 0.0;
                    };
                    g_a = smp.px.y(); g_b = smp.px.x();
                    g_ea = d1(pa * f.a, 1) + d1(pb * f.bb, 1);
                    g_eb = d1(pa * f.a, 0) + d1(pb * f.bb, 0);
                    g_ok = true;
                }
                if (rho_v > 0.0)
                {   // the frame share, in SOLID ANGLE (one measure on and off the image: an off-image sample has no pixel Jacobian)
                    Om += facing * omega;
                    Om_in += facing * pin * omega;
                }
                sin_ += pin;
                const double v = pin * pun * in_field;
                const auto band = [&](int k)
                {
                    band_sum[std::size_t(j)][std::size_t(k)] += v; band_n[std::size_t(j)][std::size_t(k)] += 1.0;
                    auto& g = bg[std::size_t(j)][std::size_t(k)];
                    g.n += 1.0; g.sx += x;
                    if (g_ok)
                    {
                        g.n_px += 1.0;
                        g.a_lo = std::min(g.a_lo, g_a - 0.5 * g_ea); g.a_hi = std::max(g.a_hi, g_a + 0.5 * g_ea);
                        g.b_lo = std::min(g.b_lo, g_b - 0.5 * g_eb); g.b_hi = std::max(g.b_hi, g_b + 0.5 * g_eb);
                    }
                };
                if (j < 4) band(j);
                // the grid columns on the vertical planes this face ends on
                if (ia == 0 and f.plane_a_lo >= 0) band(f.plane_a_lo);
                if (ia == kVisGrid - 1 and f.plane_a_hi >= 0) band(f.plane_a_hi);
                if (ib == 0 and f.plane_b_lo >= 0) band(f.plane_b_lo);
                if (ib == kVisGrid - 1 and f.plane_b_hi >= 0) band(f.plane_b_hi);
                if (keep_samples) out.samples.push_back(smp);
            }
        out.in_image[std::size_t(j)] = sin_ / double(kVisGrid * kVisGrid);
        out.unoccluded[std::size_t(j)] = nin > 0.0 ? sun / nin : 0.0;
    }
    const bool use_res = r != nullptr or cam.resolved;
    for (int k = 0; k < 4; ++k)
    {
        double none = 1.0, tot = 0.0, top = 0.0;
        std::array<double, 5> term{}, s2{};
        std::array<bool, 5> has{};
        for (int j = 0; j < 5; ++j)
        {
            const double n = band_n[std::size_t(j)][std::size_t(k)];
            if (not (n > 0.0)) continue;
            has[std::size_t(j)] = true;
            const auto& g = bg[std::size_t(j)][std::size_t(k)];
            double res = 1.0;
            if (use_res)
            {   // A2: a randomly phased lattice line falls inside a span of N gaps with P = 1 − e^{−N}, once per lattice axis
                res = 0.0;
                if (g.n_px > 0.0)
                {
                    const double sa = g.a_hi - g.a_lo, sb = g.b_hi - g.b_lo;
                    const double gap_a = r ? local_gap(rings, 0.5 * (g.a_lo + g.a_hi)) : cam.stride_px;
                    const double gap_b = r ? ray_az : cam.stride_px;
                    res = (1.0 - std::exp(-count_ratio(sa, gap_a))) * (1.0 - std::exp(-count_ratio(sb, gap_b)));
                }
            }
            term[std::size_t(j)] = out.facing[std::size_t(j)] * band_sum[std::size_t(j)][std::size_t(k)] / n * res;
            none *= 1.0 - term[std::size_t(j)];
            tot += term[std::size_t(j)];
            if (j == kTop) top = term[std::size_t(j)];
            if (r)
            {   // A1: the spacing across the edge, projected on the surface j that ends at plane k
                const Eigen::Vector3d c = g.sx / g.n, ray = c - vo;
                const double rho_c = ray.norm();
                if (rho_c > 0.0)
                {
                    const double sinb = std::abs(faces[std::size_t(j)].n.dot(ray / rho_c));
                    const double dang = j == kTop ? local_gap(rings, std::asin(std::clamp(ray.z() / rho_c, -1.0, 1.0))) : ray_az;
                    s2[std::size_t(j)] = std::pow(rho_c * dang / std::max(sinb, 1e-6), 2);   // NUMERICAL floor: avoids 0/0
                }
            }
        }
        out.measured[std::size_t(k)] = 1.0 - none;
        out.top_share[std::size_t(k)] = tot > 0.0 ? top / tot : 0.0;
        if (r)
        {   // w_jk = j's normalised share of the plane's measurement; nothing measures it (Σ = 0) ⇒ equal weights over the faces whose band exists
            double nb = 0.0, acc_s = 0.0;
            for (int j = 0; j < 5; ++j) nb += has[std::size_t(j)] ? 1.0 : 0.0;
            for (int j = 0; j < 5; ++j)
            {
                const double w = tot > 0.0 ? term[std::size_t(j)] / tot : (has[std::size_t(j)] ? 1.0 / nb : 0.0);
                acc_s += w * s2[std::size_t(j)];
            }
            out.across_spacing_m[std::size_t(k)] = std::sqrt(acc_s);
        }
    }
    out.area_px = W;
    out.area_px_uncut = Wu;
    out.frame_share = Om > 0.0 ? Om_in / Om : 0.0;
    if (W > 0.0)
    {
        out.centroid_px = m1 / W;
        out.cov_px = m2 / W - out.centroid_px * out.centroid_px.transpose();
        // c = Σ a_i B_i x_i / Σ a_i B_i with B_i = F_j·V_i: F_j a face's facing (ONE Bernoulli per face, P = f_j), V_i a sample's
        // in-image·unoccluded (P = q_i). Delta method about the means, ∂c/∂B_i = a_i (x_i − c)/W:
        //   Var(c) ≈ Σ_j f_j(1−f_j)·g_j g_jᵀ  (g_j = Σ_{i∈j} q_i a_i (x_i − c)/W: a whole face shown or not)
        //          + Σ_i f_j q_i(1−q_i)·d_i d_iᵀ  (d_i = a_i (x_i − c)/W: a sample cut or hidden, given its face shows)
        // ⚑ APPROXIMATION (flagged): samples' V_i independent given the faces. A cut line is ONE random line, so neighbouring samples'
        // V_i are correlated and this under-states the cut's share; the occlusion term shares the same caveat.
        const Eigen::Vector2d c = mx / W;
        out.centroid_xy = c;
        std::array<Eigen::Vector2d, 5> g;
        g.fill(Eigen::Vector2d::Zero());
        Eigen::Matrix2d V = Eigen::Matrix2d::Zero();
        for (const auto& e : acc)
        {
            const Eigen::Vector2d d = e.a * (e.x - c) / W;
            g[std::size_t(e.face)] += e.q * d;
            V += out.facing[std::size_t(e.face)] * e.q * (1.0 - e.q) * d * d.transpose();
        }
        for (int j = 0; j < 5; ++j)
        {
            const double f = out.facing[std::size_t(j)];
            V += f * (1.0 - f) * g[std::size_t(j)] * g[std::size_t(j)].transpose();
        }
        out.centroid_xy_var = V;
    }
    return out;
}
}  // namespace detail

inline VisiblePart visible_part(const Box& b, const Camera& cam, const Uncertainty& u, bool keep_samples = false)
{
    return detail::render(b, cam, nullptr, u, keep_samples);
}

// The LiDAR viewpoint: facing, vertical field and resolution from the ranger; the in-image · uncut · unoccluded probability of each
// sample from the labeller camera (the one whose mask labelled the rays). Occlusion along the LiDAR ray itself is not modelled.
inline VisiblePart visible_part(const Box& b, const Ranger& ranger, const Camera& labeller, const Uncertainty& u, bool keep_samples = false)
{
    return detail::render(b, labeller, &ranger, u, keep_samples);
}

}  // namespace rc::vis
