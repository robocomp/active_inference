/*
 * countable_mask_complement.h — the camera's FREE-SPACE term: the object's predicted pixels its own mask does NOT cover
 * (owner-approved 12-13, dining-set misfit; table_failures_diagnosis 12-12 item 3). SHARED by every countable class (chair, table, …),
 * header-only, pure (no OpenCV, no DSR: the mask and the camera enter as two functions the fitter stages).
 *
 * WHY. The camera channel scored only the mask's own points: a point says "the object is here", nothing said "the object is NOT
 * here". A face could therefore grow, unopposed, over every pixel the mask does not cover — the dining table's far face grew along the
 * grazing line of sight onto CHAIR_0's backrest (tourDN p1 0.61 m, p2 1.00 m), because the extension projects onto a thin strip of
 * pixels that were never part of the table's mask and nothing counted them. The mask's complement is half of the mask's likelihood;
 * this is that half.
 *
 * THE MODEL. The object's predicted visible surface is sampled (a quadrature over each camera-facing face of each SOLID part, grid
 * kFaceGrid² per face; a support region claims no solid and gives no sample). Sample x, at range ρ from the camera, stands for
 *     w = (f²·A·cos/ρ²) / px_per_point
 * camera points: its patch's image area in pixels over the image area one camera point stands for (the slice's mask area / its
 * support-point count), so a pixel of complement weighs what a pixel of mask weighs in the point channel. Its pixel's mask label is
 * outside with probability c = 1 − Φ(s/σ_px) (s the signed pixel distance to the object's mask boundary, σ_px the same projection
 * σ the LiDAR membership uses, countable_mask_membership.h). The label's likelihood is the mask's pixel-error model
 * (Model.MaskPixelErrorRate ε, the existing per-class constant, no new one): a pixel the object covers is left out of its mask with
 * probability ε, a pixel it does not cover is left out with probability 1 − ε. Against "no object at this pixel", an OUTSIDE label
 * where the object is visible with probability a has the likelihood ratio a·ε/(1 − ε) + (1 − a) = 1 − a·κ, κ = (1 − 2ε)/(1 − ε):
 *     E = Σ_x  w · c · (−log(1 − a·κ))
 * — the expected complement energy under the label's own uncertainty (the INSIDE half is the point channel's, never counted here).
 * A pixel missing from the mask through segmentation error costs at most −log(ε/(1 − ε)·… ) per pixel, never infinity.
 *
 * WHAT HOLDS RATHER THAN REFUTES (CONCEPT_AGENT_LIFECYCLE.md: occlusion holds). a = V · (1 − τ) · P_in:
 *  · V = P(nothing known stands in front of x) = Φ((t_o − ρ)/σ_o): t_o the first crossing of the camera ray with the room's WALLS
 *    and the other objects' published boxes (beam_room.h first_room_crossing, the floor excluded — a floor-standing object's own
 *    footprint is not hidden by the floor), σ_o² = that surface's σ along the ray + the model's own point variance at ρ. A chair in
 *    front of the table's pixel hides it: the pixel is not evidence against the table.
 *  · τ = the part's TRANSMISSION ([[shape.part]] transmission, default 0 = opaque): the fraction of a see-through part's projected
 *    area through which the background shows (slatted backrest, open frame). A ray through a transmissive cell is not evidence
 *    against the part. Generic, per class, FLAGGED: no class sets one yet.
 *  · P_in = (1 − p_d) + p_d·Φ((r_d − r)/σ_x): NI1 follow-up 1/2's outline variant — a part whose outline is a box OR a disc with
 *    P(disc) = p_d (round_share of the object's size) has its box corners outside the disc; a box corner the round table's mask does
 *    not cover is the shape model's own error, not evidence against the extent. r = the sample's horizontal distance from the part's
 *    centre, r_d = ½·min(w, h) the disc's radius, σ_x the model's point σ at ρ. This is F2's per-part outline error entering the
 *    camera's free space ONCE, as the expectation over the two outlines (whose variance F2 adds to a contact); p_d = 0 ⇒ 1.
 *
 * STATED LIMITS. The quadrature's grid (kFaceGrid) is numerical, not a model constant. A sample whose pixel falls outside the image
 * is unobserved and gives nothing (the image border is a hard edge of the data, as for the points). Self-occlusion among the object's
 * own parts is not tested: a part hidden behind another part of the same object projects inside that part's mask, where c ≈ 0.
 * The proportions' derivative is not taken (the GN carries θ only for this term).
 */
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "../../common/ai_belief/beam_room.h"   // rc::ai::beam::RoomSurfaces, first_room_crossing (walls + neighbours)
#include "countable_mask_membership.h"          // projection_sigma_px (inline; the class's OpenCV build() is not used here)
#include "countable_image_projection.h"         // rc::image::CameraIntrinsics (the recorded camera, ComplementSource)
#include "countable_visible_part.h"             // rc::vis::Opening (doors in the occluder walls)

namespace rc::complement
{

inline constexpr int kFaceGrid = 6;   // NUMERICAL: the quadrature's samples per face edge (kFaceGrid² per face)

// The inputs the complement's two functions are built from, recorded by the replay dump (object replay bench, Task 1b) so that a
// replay rebuilds `project` and `signed_px` exactly (rc::replay::rebuild_complement): the camera pose and the delivered image size
// (project_to_zed's arguments), the camera (CameraAPI's intrinsics), and the slice's mask pixels (MaskMembership::build's input).
// Staged by CountableFitter::build_complement; the term itself never reads it.
struct ComplementSource
{
    Eigen::Matrix4f zed_T_room = Eigen::Matrix4f::Zero();   // room → camera, at the mask's stamp
    std::int32_t cols = 0, rows = 0;                         // the DELIVERED image (the mask pixels live there)
    rc::image::CameraIntrinsics camera;                      // model kModelUnknown ⇔ not recorded (an older dump)
    std::vector<Eigen::Vector2f> mask_pixels;                // the slice's pkt.mask_pixels[pixel_begin, pixel_end)
    // The probe guard (countable_image_projection.h kProbePoints): CameraAPI::project's input and output, recorded live, so the
    // replay can check its copy of the pinhole projection against the real libdsr bit for bit.
    std::vector<Eigen::Vector3d> probe_cam;
    std::vector<Eigen::Vector2d> probe_uv;
};

// One cycle's camera complement, staged by the fitter from the assigned ZED slice (the same inputs as the LiDAR membership).
struct MaskComplement
{
    Eigen::Vector3f origin = Eigen::Vector3f::Zero();                                    // the camera, room frame
    std::function<std::optional<Eigen::Vector3f>(const Eigen::Vector3f&)> project;       // room → (col, row, depth); nullopt off-image
    std::function<float(float, float)> signed_px;                                         // signed px distance to the object's mask (+ in)
    float f_px = 0.0f, stride_px = 1.0f;                                                  // focal (px), the mask raster's stride (px)
    float sigma_range_m = 0.0f, sigma_chain_m = 0.0f, mot_pos_var_m2 = 0.0f;              // projection_sigma_px's inputs
    double eps = 0.0;                                                                     // Model.MaskPixelErrorRate
    double px_per_point = 0.0;                                                            // image area (px²) one camera point stands for
    rc::ai::beam::RoomSurfaces occluders;                                                 // walls + neighbours (floor off)
    std::vector<rc::vis::Opening> openings;                                               // doors in occluders.walls (the renderer's P(solid))
    ComplementSource source;                                                              // project's and signed_px's inputs (replay)
    bool ok() const
    {
        return project and signed_px and f_px > 0.0f and px_per_point > 0.0 and eps > 0.0 and eps < 0.5;
    }
};

// A solid part of the model, world frame.
struct Part
{
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    double yaw = 0.0;
    Eigen::Vector3d half = Eigen::Vector3d::Zero();
    double transmission = 0.0;   // τ
    double p_disc = 0.0;         // P(the outline is a disc), outline-variant parts only
};

inline double Phi(double z) { return 0.5 * std::erfc(-z / std::numbers::sqrt2); }

// The number of residual slots for `n_parts` parts (fixed indexing: a slot that is not applicable at θ is 0, so differences align).
inline std::size_t n_slots(std::size_t n_parts) { return n_parts * 6u * std::size_t(kFaceGrid * kFaceGrid); }

// r_i = √(2 E_i) per slot into r (resized), and Σ E_i returned. point_var(ρ) = the model's point variance at range ρ (m²).
template <class VarFn>
double residuals(std::span<const Part> parts, const MaskComplement& mc, VarFn&& point_var, std::vector<double>& r)
{
    r.assign(n_slots(parts.size()), 0.0);
    const double kappa = (1.0 - 2.0 * mc.eps) / (1.0 - mc.eps);
    const Eigen::Vector3d o = mc.origin.cast<double>();
    double E = 0.0;
    std::size_t slot = 0;
    for (const Part& P : parts)
    {
        const double cy = std::cos(P.yaw), sy = std::sin(P.yaw);
        const std::array<Eigen::Vector3d, 3> ax{Eigen::Vector3d(cy, sy, 0.0), Eigen::Vector3d(-sy, cy, 0.0), Eigen::Vector3d::UnitZ()};
        const double r_disc = std::min(P.half.x(), P.half.y());
        for (int k = 0; k < 3; ++k)
            for (const double sg : {-1.0, 1.0})
            {
                const Eigen::Vector3d n = sg * ax[std::size_t(k)];
                const Eigen::Vector3d fc = P.c + sg * P.half(k) * ax[std::size_t(k)];
                const double facing = n.dot(o - fc);   // > 0: the face looks at the camera (planar: the same for every sample)
                const int i = (k + 1) % 3, j = (k + 2) % 3;
                const double A = (2.0 * P.half(i) / kFaceGrid) * (2.0 * P.half(j) / kFaceGrid);
                for (int a = 0; a < kFaceGrid; ++a)
                    for (int b = 0; b < kFaceGrid; ++b, ++slot)
                    {
                        if (not (facing > 0.0) or not (A > 0.0)) continue;
                        const double ua = -1.0 + (2.0 * a + 1.0) / kFaceGrid, ub = -1.0 + (2.0 * b + 1.0) / kFaceGrid;
                        const Eigen::Vector3d x = fc + ua * P.half(i) * ax[std::size_t(i)] + ub * P.half(j) * ax[std::size_t(j)];
                        const Eigen::Vector3d d = x - o;
                        const double rho = d.norm();
                        if (not (rho > 0.0)) continue;
                        const auto px = mc.project(x.cast<float>());
                        if (not px) continue;                                           // off the image: unobserved
                        const double w = double(mc.f_px) * double(mc.f_px) * A * (facing / rho) / (rho * rho) / mc.px_per_point;
                        const float s = mc.signed_px((*px)(0), (*px)(1));
                        const float spx = rc::projection_sigma_px(mc.f_px, std::max(1e-3f, (*px)(2)), mc.sigma_range_m, mc.sigma_chain_m,
                                                                   mc.mot_pos_var_m2, mc.stride_px);
                        const double c = 1.0 - Phi(double(s) / double(spx));         // P(the pixel is outside the mask)
                        if (not (c > 0.0)) continue;
                        const double vx = point_var(rho);
                        // V: nothing known (a wall, another object) in front of x
                        double V = 1.0;
                        const auto oc = rc::ai::beam::first_room_crossing(o, d / rho, rho + 10.0 * std::sqrt(vx) + 1.0, mc.occluders);
                        if (std::isfinite(oc.t)) V = Phi((oc.t - rho) / std::sqrt(oc.sigma_r * oc.sigma_r + vx));
                        // P_in: the outline variant (a box corner outside the disc is the shape model's error)
                        double Pin = 1.0;
                        if (P.p_disc > 0.0)
                        {
                            const double rr = (x - P.c).head<2>().norm();
                            Pin = (1.0 - P.p_disc) + P.p_disc * Phi((r_disc - rr) / std::sqrt(vx));
                        }
                        const double av = V * (1.0 - P.transmission) * Pin;
                        const double Ei = w * c * -std::log1p(-av * kappa);
                        if (Ei > 0.0) { r[slot] = std::sqrt(2.0 * Ei); E += Ei; }
                    }
            }
    }
    return E;
}

}  // namespace rc::complement
