/*
 * countable_projection.h — camera-projection unit for countable_concept (extracted from CountableFitter).
 *
 * Owns the ZED CameraAPI (lazily bound to the "zed" node) and everything that projects the fitted bed model
 * through the camera extrinsic/intrinsic: room_T_zed_matrix (the camera→room extrinsic, room→body pinned to a
 * capture stamp), compute_projected_roi (the model box → normalised in-image ROI for the controller's lock-on),
 * and compute_silhouette_existence (PIXEL-LEVEL silhouette existence evidence — occupancy / absence / occlusion
 * against the current YOLO foreground). Holds the graph, the InnerEigenAPI, and the mask-packet source
 * (MaskIngestor). Plain class (no Q_OBJECT).
 */

#pragma once

#include <algorithm>

#include <cmath>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>
#include <dsr/api/dsr_camera_api.h>

#include "../../common/contour_edge/contour_edge_project.h"   // rc::edges::ContourSet — shared silhouette + its null

#include "countable_instance.h"      // rc::CountableInstance, CountableState, rc::FrontCue
#include "countable_vertical_span.h" // the body's z-band
#include "countable_image_projection.h"   // rc::image::project_room_to_frame (project_to_zed's arithmetic, shared with the replay)
#include "../../common/mask_ingestor/mask_ingestor.h"

namespace cv { class Mat; }             // forward-decl: OpenCV lives only in countable_projection.cpp

namespace rc {

// PIXEL-LEVEL silhouette existence evidence (EXISTENCE_BELIEF_PLAN.md, mask channel). Projects the solid box's
// CAMERA-FACING vertical side faces (back-face culled by outward normal; the top face only when the camera is
// above H) onto the image and, over the predicted-VISIBLE pixels, counts how many are lit by a "bed"
// YOLO mask (e_occ ⇒ still there) vs by nothing at all (e_free ⇒ predicted-visible-but-ABSENT ⇒ evidence it is
// gone, EVEN WITH NO YOLO MASK this frame). Pixels covered by a NON-bed mask are OCCLUDED (a nearer object
// hides the bed) and excluded from n_detectable → HOLD, never false absence. n_detectable==0 (out of
// FoV / fully occluded / camera inside the footprint) ⇒ the caller HOLDs. Feeds rc::exist::mask_evidence.
struct SilhouetteExistence
{
    float e_occ = 0.0f, e_free = 0.0f;
    int   n_total      = 0;    // silhouette samples attempted (the camera-facing faces) — the "whole object"
    int   n_detectable = 0;    // samples that land in the real camera FRUSTUM and are un-occluded (0 ⇒ HOLD)
    int   n_central    = 0;    // detectable samples in the CENTRAL image region (the ZED resolves those; a
                               // peripheral bed is unreliable — the robot isn't really looking AT it)
    // Silhouette centroid accumulators (image px) + the frame size, for the size-invariant central_frac
    // below. Summed over the DETECTABLE samples only, so an occluded or off-frustum part of the object
    // cannot drag the centroid toward a region the camera never saw.
    double sum_col = 0.0, sum_row = 0.0;
    int    img_w = 0, img_h = 0;
    int   n_occluded   = 0;    // in-frustum samples hidden by a nearer (non-bed) mask
    float mean_range_m = 0.0f; // mean camera→silhouette depth over the detectable samples (absence confidence ∝ 1/range)
    // Projected FILL: the silhouette's pixel span as a fraction of the image, max over the two axes. Measured
    // over ALL forward-projecting samples INCLUDING those that land outside the frame — an object that
    // overflows the frame must read fill > 1, which is exactly the "too close" signal. Feeds the shared
    // detector envelope (common/detectability): P(detect) falls at BOTH ends of fill, so a mask missing from
    // nose-to-nose range is expected rather than evidence of absence.
    float fill = 0.0f;
    // "Should be visible" fraction: n_detectable / n_total. Absence is only evidence of removal in
    // proportion to how much of the object the sensor could actually have seen from here (real FoV).
    float in_fov_frac() const { return n_total > 0 ? static_cast<float>(n_detectable) / n_total : 0.0f; }
    // ★★CENTRALITY IS ABOUT WHERE THE OBJECT IS, NOT HOW MUCH OF IT FITS IN A BOX.
    // The old form counted the FRACTION of silhouette samples landing inside a 50%x50% central box, which
    // is a SIZE measurement wearing an attention label: an object bigger than the box can never score well
    // from ANY position. Measured on hood 2026-08-17 (n=22 323 in-view cycles):
    //     roi_fill 0.00-0.25  central_frac med 0.441
    //     roi_fill 0.25-0.50  central_frac med 0.080
    //     roi_fill 0.50-0.75  central_frac med 0.000
    // and p_detect = envelope(fill) * in_fov_frac * central_frac, where the envelope PEAKS around
    // fill 0.3-0.6 — so the two factors pull against each other, and hardest exactly where the view is
    // best. Net effect: median p_detect 0.078 while the detector actually fired on 38% of those cycles.
    // Since absence AND confirmation are both scaled by p_detect, that silenced the camera in both
    // directions and left the LiDAR carve to decide alone (ex_p 0.959 -> 0.053 on hood_1).
    // ★The size-invariant question is where the silhouette's CENTROID sits relative to the principal
    // point. chair_concept already scored it this way (1 - centroid_radius); this brings the rest into
    // line with the one that had it right, rather than inventing a sixth variant.
    // ★NOTE central_region_frac_ no longer participates: a normalised radius has no box to size.
    float central_frac() const
    {
        if (n_detectable <= 0 or img_w <= 0 or img_h <= 0) return 0.0f;
        const float cx = static_cast<float>(sum_col / n_detectable);
        const float cy = static_cast<float>(sum_row / n_detectable);
        const float xn = (cx - 0.5f * img_w) / (0.5f * img_w);   // [-1,1], 0 = principal point
        const float yn = (cy - 0.5f * img_h) / (0.5f * img_h);
        return std::clamp(1.0f - std::hypot(xn, yn), 0.0f, 1.0f);
    }
};

class CountableProjection
{
public:
    CountableProjection(std::shared_ptr<DSR::DSRGraph> graph,
                    DSR::InnerEigenAPI* inner_eigen,
                    MaskIngestor* mask_ingestor,
                    std::string concept_class)
        : G_(std::move(graph)), inner_eigen_(inner_eigen), mask_ingestor_(mask_ingestor),
          concept_class_(std::move(concept_class)) {}
    // The body's z-band is the INSTANCE's (inst.ai2_belief.params().span(), or the span passed in): the projection holds none.

    // room_T_zed (camera→room). pose_ts_ms pins the room→body hop to the mask's capture time (Nearest RT
    // query); the rigid body→zed mount is always queried latest. 0 → current pose.
    std::optional<Eigen::Matrix4d> room_T_zed_matrix(std::uint64_t pose_ts_ms = 0) const;
    // Project the current model through the camera extrinsic → normalised in-image ROI (centre
    // offset + fill), stored on the instance for the controller's centring/dwell lock-on search.
    void compute_projected_roi(CountableInstance& inst);
    SilhouetteExistence compute_silhouette_existence(const CountableInstance& inst);

    // ── Appearance-based FRONT (door) detection ──────────────────────────────────────────────────────
    // Project the FITTED 3D box (from the belief, NOT YOLO's 2D mask) into the live ZED RGB and score
    // vertical-edge (door-ness) energy per visible vertical face; the door face (handle + seams = strong
    // vertical lines) wins over the plain sides. Because it uses the belief's own box it keeps working when
    // the robot is too close for YOLO to still detect the bed. Returns a FrontCue {bearing_rad = room-frame
    // yaw of the winning face's OUTWARD normal (direction the door faces), confidence = (max−second)/(max+eps)}
    // or nullopt if <2 faces qualify / the RGB is empty / the extrinsic is unavailable / confidence < the gate.
    // stamp_ms pins the room→body extrinsic hop to the frame's capture time. Uses OpenCV (projection unit only).
    // `span`: the instance's (where the box stands: floor [0, H], hanging [H − e, H], resting [b, H]).
    std::optional<FrontCue> detect_front(const CountableState& s, const rc::countable::VerticalSpan& span, const cv::Mat& rgb,
                                         std::uint64_t stamp_ms);

    // ── The CLASSIFIER-FREE contour channel's geometry ───────────────────────────────────────────────
    // The believed box's most visible vertical face, projected into the ZED, plus the null it is scored
    // against: the same face slid ±1/±1.6 of its own width along the SUPPORT PLANE in 3-D and
    // reprojected. Construction is shared (common/contour_edge/contour_edge_project.h) — the trap it
    // encodes (a control displaced in IMAGE pixels stops being a like-for-like comparison as soon as the
    // object leaves the surface its neighbours are made of) cost door_concept a live door, and is not
    // door-specific.
    //
    // ★PINNED TO THE FRAME'S CAPTURE STAMP, like detect_front and unlike compute_silhouette_existence.
    // The contour is compared against THOSE pixels, so it must be where the object was when they were
    // taken; at 1 m/s a 100 ms lag is 10 cm, which at close range is tens of pixels of pure bias — and
    // the channel would read it as the belief being wrong rather than as the clock being wrong.
    //
    // Returns an empty face when the camera/transform are unavailable or a corner falls behind the
    // camera: NOT MEASURED, which a caller must never read as a refutation.
    // `frame_cols/rows`: the size of the image the contour will be scored against. Passed rather than
    // remembered, because the CameraAPI's intrinsic size and the delivered frame's need not agree, and a
    // silent mismatch puts the contour somewhere plausible but wrong — which the channel would read as
    // the object having moved rather than as a scaling bug.
    rc::edges::ContourSet compute_contour_set(const CountableInstance& inst, std::uint64_t stamp_ms,
                                              int frame_cols, int frame_rows);

    // Bind the ZED CameraAPI if it is not bound yet (the lazy bind compute_projected_roi, compute_silhouette_existence and
    // compute_contour_set each do on entry). Returns whether a CameraAPI is bound. Main/compute thread only.
    bool ensure_camera();

    // K2b (from the legacy chair's ChairFitter::best_view_distance): the range at which an object of this width and height fills
    // the ZED frame at the detector envelope's BEST fill (rc::detect::best_fill) — where it is seen best. nullopt without a bound
    // CameraAPI, a degenerate size or an envelope with no best fill. The approach stands at least this far (object_approach_geometry.h).
    std::optional<float> best_view_distance(float width_m, float height_m, float min_fill, float max_fill, float soft);

    // A room point in the DELIVERED image: (col, row, depth) with depth = the camera-frame forward coordinate, scaled
    // intrinsic->delivered exactly as compute_contour_set. nullopt when depth < 0.20 m (near clip), the point is
    // outside the image, there is no CameraAPI (not bound yet), or a size is <= 0.
    // ★THIS METHOD AND focal_px NEVER BIND THE CameraAPI. The binders are ensure_camera() (above),
    // compute_projected_roi, compute_silhouette_existence and compute_contour_set. CountableFitter::run_inference calls
    // ensure_camera() explicitly before building the LiDAR membership (Model.LidarMeasuresOnGated), so the membership
    // never depends on which of the others happened to run first.
    std::optional<Eigen::Vector3f> project_to_zed(const Eigen::Matrix4f& zed_T_room, const Eigen::Vector3f& p_room,
                                                  int frame_cols, int frame_rows) const;
    // Mean focal length in DELIVERED pixels, 1/2 (fx*sx + fy*sy); 0 when unavailable.
    float focal_px(int frame_cols, int frame_rows) const;
    // The bound camera's intrinsics as project_to_zed uses them (the replay dump records them with the mask complement, so the
    // replay rebuilds the same projection: rc::image::pinhole_project). Default (model unknown) when there is no CameraAPI.
    rc::image::CameraIntrinsics intrinsics() const;
    // CameraAPI::project at `p` (camera frame), for the replay's probe guard; NaN when there is no CameraAPI.
    Eigen::Vector2d camera_project(const Eigen::Vector3d& p) const;

    // Config knobs for detect_front: minimum projected face area (px²) to score, and the minimum door-ness
    // margin (confidence) below which the cue is suppressed (returned as nullopt). Set once from config.
    void set_front_params(float min_face_area_px, float min_confidence)
    { front_min_face_area_px_ = min_face_area_px; front_min_confidence_ = min_confidence; }

    // Door-ness self-test (OpenCV): a synthetic "handle+seams" patch (strong vertical lines) must score higher
    // than a flat/plain patch. Standalone; called alongside the pure-Eigen belief self_test at startup.
    static bool self_test();

    // Central-image box fraction: a detectable sample inside [f, 1-f]² of the image counts as "central"
    // (looking AT the bed) → central_frac → p_detect → removal. Set once from config (default 0.25).
    void set_central_region_frac(float f) { central_region_frac_ = f; }

    // Room delimiting polygon (room frame), pushed by the fitter. Used ONLY as an occluder for the silhouette's
    // line-of-sight test: a sample the camera cannot actually reach is not evidence of absence. Empty ⇒ no test.
    void set_room_polygon(std::vector<Eigen::Vector2f> poly) { room_polygon_ = std::move(poly); }

private:
    std::shared_ptr<DSR::DSRGraph>  G_;
    DSR::InnerEigenAPI*             inner_eigen_ = nullptr;
    MaskIngestor*                   mask_ingestor_ = nullptr;
    std::string                     concept_class_;   // Concept.Class: the mask label that is OURS (the rest occlude)
    std::unique_ptr<DSR::CameraAPI> camera_api_;   // ZED intrinsics, lazily bound to the "zed" node
    std::vector<Eigen::Vector2f>    room_polygon_;  // room walls, as OCCLUDERS for the line-of-sight test
    float                           central_region_frac_ = 0.25f;
    float                           front_min_face_area_px_ = 900.0f;   // detect_front: min projected face area (px²)
    float                           front_min_confidence_   = 0.10f;    // detect_front: min door-ness margin to emit
};

}  // namespace rc
