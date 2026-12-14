#pragma once

// ─── THE ROBOT IS IN ITS OWN PICTURE: explain mask pixels by the robot's body, whatever their label ─────────────
//
// ★WHY. The ZED hangs at body (0, -0.075, +0.945) looking straight ahead with a 78° vertical FoV, so its bottom
// image rows land on the robot's own top plate. YOLOE names that plate whatever it resembles: tourDY labelled it
// "bed" in nearly every frame (conf 0.26–0.65, 10–13.7k px, flat at z 0.79–0.80, within 0.3 m of the camera) and
// the bed agent consumed it. The filter this replaces (YoloProcessor::postprocess_yolo_detections, still the
// fallback when no mount is known) dropped a whole detection only when it was labelled "table" AND its bbox touched
// a hand-drawn 2-D tray polygon (Yolo.tray_mask_polygon) — so any other label on the plate passed, and a real table
// whose bbox merely reached the image bottom was deleted. Its INTENT is kept: pixels the robot's body explains are
// not evidence of a world object; things the robot CARRIES on the plate (a bottle) are world and stay.
//
// THE MODEL. Every masked pixel was produced either by the world or by the robot's body. The body is the robot's
// convex ground silhouette (rc::RobotFootprint, robot = body frame in the plane: x right, y forward) extruded up to
// the top of the plate, `top_z_m` in the body frame (0.770 = the max z of the plate in webots-shadow/protos/meshes/
// shadow.stl; the body frame is shadow.json's `body`, which carries the zed mount). With the point's own position
// noise σ:
//     P_body(p) = Φ(-s(p_xy)/σ) · P(body | p_z, over the silhouette),    s = signed distance (> 0 outside)
// The first factor is rc::self_body's Φ(s/σ) world term (the countable agents' birth weight). The second is a
// likelihood ratio, not a half-space: the body's visible surface is a thin layer AT the plate top, while a carried
// object's surface fills the slab between the plate and the camera (self_body_p_body_over_plate). That z term is
// what keeps a carried bottle as world, which the xy-only birth term, built for floor-standing furniture, did not
// need — and a half-space Φ((top-z)/σ) would have put every point measured ON the plate at exactly 1/2.
//   * With depth, p is the pixel's deprojected point carried into the body frame by the STATIC body←camera mount —
//     no localisation enters, so σ is only the surface noise.
//   * Without depth (stereo dropout on the near, low-texture plate) the evidence is the RAY alone: the camera is
//     rigidly mounted above the plate, so a ray that lands on the plate's top face sees the body unless something
//     stands on it, and P_body = Φ(-s(q_xy)/σ) at the ray's intersection q with the plate plane. That is the body
//     projected into the image — the geometric version of the hand-drawn polygon.
//
// WHAT HAPPENS TO A DETECTION.
//   * f = mean P_world over its pixels is the share of the detection that is evidence for a world object; the
//     detector's confidence (P of its class for this REGION) is multiplied by it.
//   * pixels whose MAP explanation is the body (P_body > P_world) are carved out of the mask, so a real object that
//     bleeds onto the plate keeps its world pixels and loses the plate's.
//   * the detection is dropped when nothing is left or when conf·f falls below the CALLER's acceptance floor — for
//     YOLO that is Yolo.conf_thresh, the detector's own floor, so no new cut enters: the plate-as-bed (f ≈ 0.02)
//     simply no longer clears the bar a detection had to clear in the first place.
// ⚠FLAGGED: the per-pixel carve is a decision at P_body = 1/2. A published mask is binary, so SOME decision is
// unavoidable; 1/2 is the minimum-error (MAP) rule for two hypotheses with equal costs, not a tuned number.
//
// Pure Eigen/OpenCV, DSR- and ONNX-free: unit-tested in retina/tests/test_seg_postprocess.cpp.

#include "seg_detection.h"
#include "self_body/self_body.h"   // common/: signed_distance, p_world (the countable agents' self-body term)

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>   // boundingRect

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace rc
{

struct SelfBodyModel
{
    std::vector<Eigen::Vector2f> footprint;   // convex CCW silhouette, body frame xy (rc::RobotFootprint::polygon())
    float top_z_m = 0.770f;                    // top of the plate, body frame (shadow.stl)
    float sigma_m = 0.03f;                     // per-point surface noise (the countable agents' AI2SigmaBaseM)
    [[nodiscard]] bool valid() const { return footprint.size() >= 3 and sigma_m > 0.0f; }
};

// One camera frame as the body sees it. Camera axes are retina's zed convention: x right, y = DEPTH, z up
// (deproject p = ((col-cx)·d/fx, d, (cy-row)·d/fy)), exactly as GraphPublisher::upload_masks does.
struct SelfBodyView
{
    std::span<const float> depth;              // row*width+col, camera depth (m); non-finite / <= 0 = no depth
    int   width = 0, height = 0;
    float fx = 0.f, fy = 0.f, cx = 0.f, cy = 0.f;
    Eigen::Affine3f body_T_cam = Eigen::Affine3f::Identity();   // the static mount (shadow.json body→zed)
};

struct SelfBodyStats
{
    int  dropped   = 0;   // detections the body explains entirely (or below the floor once it is accounted for)
    long carved_px = 0;   // pixels removed from surviving and dropped masks
};

// P(body | measured height z) for a point ABOVE THE SILHOUETTE. Two generative stories for that point:
//   body:  the camera sees the plate's top face, so z ~ N(top, σ) — a thin layer AT the top;
//   world: something carried on the plate, whose surface can be anywhere between the plate and the camera (a ray
//          that reaches the plate region from above crosses only that slab), so z ~ U(top, cam_z) ⊛ N(0, σ).
// Equal priors (⚠ uninformative: nothing says how often the robot carries something). The density contrast — not a
// boundary — is what separates them: ON the plate the body is ~2.3x likelier, a bottle's surface 5 cm above it is
// world. Below the plate the world density vanishes (nothing is inside the solid) and the body wins.
[[nodiscard]] inline float self_body_p_body_over_plate(const SelfBodyModel& m, float z, float cam_z)
{
    const float sg = m.sigma_m;
    const float u  = (z - m.top_z_m) / sg;
    const float slab = std::max(cam_z - m.top_z_m, sg);
    const float n_body  = std::exp(-0.5f * u * u) / (sg * std::sqrt(2.0f * static_cast<float>(M_PI)));
    const float Phi_lo  = 0.5f * std::erfc(-u / std::sqrt(2.0f));
    const float Phi_hi  = 0.5f * std::erfc(-(z - cam_z) / (sg * std::sqrt(2.0f)));
    const float n_world = (Phi_lo - Phi_hi) / slab;
    if (n_body + n_world <= 0.0f)
        return u > 0.0f ? 0.0f : 1.0f;   // both underflow: far above the slab is world, far below is the solid
    return n_body / (n_body + n_world);
}

// P(pixel was produced by the world) — see the header for the model.
[[nodiscard]] inline float self_body_p_world(const SelfBodyModel& m, const SelfBodyView& v, int row, int col,
                                             float r_far2)
{
    const Eigen::Vector3f ray_cam((static_cast<float>(col) - v.cx) / v.fx, 1.0f,
                                  (v.cy - static_cast<float>(row)) / v.fy);
    const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(v.width)
                            + static_cast<std::size_t>(col);
    const float d = idx < v.depth.size() ? v.depth[idx] : 0.0f;
    const Eigen::Vector3f o = v.body_T_cam.translation();
    if (std::isfinite(d) and d > 0.0f)
    {
        const Eigen::Vector3f p = v.body_T_cam * (ray_cam * d);
        if (p.head<2>().squaredNorm() > r_far2)
            return 1.0f;   // broad phase: beyond the silhouette + 6σ the point is world to float precision
        const float p_in = 1.0f - self_body::p_world(self_body::signed_distance(m.footprint, p.head<2>()), m.sigma_m);
        return 1.0f - p_in * self_body_p_body_over_plate(m, p.z(), o.z());
    }
    // No depth: where does the ray meet the plate's plane?
    const Eigen::Vector3f r = v.body_T_cam.linear() * ray_cam;
    if (r.z() >= 0.0f)
        return 1.0f;
    const float lambda = (m.top_z_m - o.z()) / r.z();
    if (lambda <= 0.0f)
        return 1.0f;
    const Eigen::Vector2f q = (o + lambda * r).head<2>();
    if (q.squaredNorm() > r_far2)
        return 1.0f;
    return self_body::p_world(self_body::signed_distance(m.footprint, q), m.sigma_m);
}

// Explain away the robot's own body in every detection (see the header). `conf_floor` is the caller's acceptance
// floor (Yolo.conf_thresh for YOLO; 0 keeps every detection that still has pixels).
inline SelfBodyStats explain_away_self_body(std::vector<SegDetection>& dets, const SelfBodyModel& m,
                                            const SelfBodyView& v, float conf_floor)
{
    SelfBodyStats st;
    if (not m.valid() or v.width <= 0 or v.height <= 0 or v.fx <= 0.0f or v.fy <= 0.0f)
        return st;
    float r_circ = 0.0f;
    for (const auto& p : m.footprint) r_circ = std::max(r_circ, p.norm());
    const float r_far  = r_circ + 6.0f * m.sigma_m;
    const float r_far2 = r_far * r_far;
    const cv::Rect frame(0, 0, v.width, v.height);

    // Mutate first, then erase: a remove_if predicate must not modify the elements it is asked about.
    const auto explain = [&](SegDetection& d) -> bool   // true ⇒ drop
    {
        if (d.mask.empty() or d.mask.type() != CV_8UC1 or d.mask.size() != frame.size())
            return false;   // nothing this model can attribute
        const cv::Rect roi = d.bbox & frame;
        double acc = 0.0;
        long n = 0, kept = 0;
        std::vector<cv::Point> body_px;
        for (int row = roi.y; row < roi.y + roi.height; ++row)
        {
            const std::uint8_t* mrow = d.mask.ptr<std::uint8_t>(row);
            for (int col = roi.x; col < roi.x + roi.width; ++col)
            {
                if (mrow[col] <= 127)
                    continue;
                const float pw = self_body_p_world(m, v, row, col, r_far2);
                acc += pw;
                ++n;
                if (pw < 0.5f)   // MAP: the body explains this pixel better than the world (flagged in the header)
                    body_px.emplace_back(col, row);
                else
                    ++kept;
            }
        }
        if (n == 0)
            return false;
        st.carved_px += static_cast<long>(body_px.size());
        d.confidence *= static_cast<float>(acc / static_cast<double>(n));
        if (kept == 0 or d.confidence < conf_floor)
        {
            ++st.dropped;
            return true;
        }
        if (not body_px.empty())
        {
            d.mask = d.mask.clone();   // never write into a buffer another holder might share (CLAUDE.md cv::Mat rule)
            for (const auto& p : body_px)
                d.mask.at<std::uint8_t>(p) = 0;
            d.bbox = cv::boundingRect(d.mask);
        }
        return false;
    };
    std::vector<SegDetection> kept_dets;
    kept_dets.reserve(dets.size());
    for (auto& d : dets)
        if (not explain(d))
            kept_dets.push_back(std::move(d));
    dets = std::move(kept_dets);
    return st;
}

} // namespace rc
