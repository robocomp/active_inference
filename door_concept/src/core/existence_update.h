// existence_update.h — Task 8 of the door-existence model: ONE FRAME OF EVIDENCE INTO ONE PLACE BELIEF. The helpers
// DoorCore::update_existence (door_existence.cpp) and the birth path (door_core.cpp) share, so a pending candidate and a
// live door are judged by the same likelihoods (spec §3.6: birth and survival use the same model). DSR-free.
//
// Per place θ and fresh frame (spec §3.4/§3.5, task-8 brief):
//   · for each camera that ran (ZED: a fresh mask packet; ricoh: a fresh ricoh frame and its model): door_view →
//     detect_prob → ViewLedger::observe → add_bernoulli with the association weight of this frame's detection of θ;
//   · geometry (a fresh RGB frame, mask or not): the leaf contour's across-boundary gradient against the SAME frame's
//     control placements (slid along the leaf's own plane) → add_geometry with μ0, s² from the controls and μ1 = μ0 + d·s
//     (d = 2, the flagged starting value — no bench statistic of a true door exists in tests/data; fixed within a session);
//   · a commanded actuation seen satisfied → add_actuation once;
//   · recompute every touched view.
// Nothing here decides; door_decision.h does, on PlaceBelief::L().
#pragma once
#include <unordered_map>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "open_attempt.h"
#include "camera_model.h"
#include "detector_model.h"
#include "door_existence.h"
#include "door_visibility.h"
#include "place_belief.h"
#include "object_confusion.h"
#include "../../../common/contour_edge/contour_edge_check.h"
#include <opencv2/core.hpp>

namespace rc::door::core
{
/// One detection of this frame as the existence model sees it (the core's DetectionView: its room xy and variance).
struct FrameDetection
{
    Vec2f xy = Vec2f::Zero();
    float xy_var = -1.0f;      // < 0 ⇒ the classic detection noise
    int   sensor = 0;          // 0 ZED, else ricoh
    float w = 1.0f;            // its reliability: YOLO confidence x (ricoh) the wall/variance weight x P(unclaimed by another concept)
    bool admissible = true;    // a frame the fit would refuse (truncated, or moving off-centre: DoorCore::frame_admissible) — a
                               // detection there may neither confirm nor refute the place it lands on: that camera's frame is no trial
    // The mask's IMAGE extent (pixels of its own camera): top and bottom row and its mean column. NaN = unknown (a 360 slice: its
    // pixels are not in a projection this core models) ⇒ the extent says nothing (mask_extent_lr = 1).
    float row_top = std::numeric_limits<float>::quiet_NaN(), row_bottom = std::numeric_limits<float>::quiet_NaN();
    float col = std::numeric_limits<float>::quiet_NaN();
};

/// ★MASK EXTENT AS A LIKELIHOOD RATIO (2026-12-12, door_22; rebuilt after review I4). The detection's vertical image extent e_obs against
/// the one THIS door predicts in that camera, e_pred (its centre line, floor to lintel, projected; clipped to the image; less the rows a
/// nearer masked object hides). With y = ln(e_obs / e_pred):
///   p(y | the mask is THIS door's) = (1 − φ) N(y; 0, σ²) + φ ∫ U(u; 0, 1] N(y − ln u; 0, σ²) du     (whole, or a FRAGMENT: a part of it)
///                                  = (1 − φ) N(y; 0, σ²) + φ e^{y + σ²/2} Φ(−(y + σ²)/σ)
///   p(y | clutter)                 = 1 / ln H                                                       (scale-free: any height, 1 px to the image's H)
///   σ² = (σ_h / h)² + (σ_px² + 2 σ_seg²)(1/e_pred² + 1/e_obs²)    — the door's height prior (CONSERVATIVE: the prior sd, not the posterior),
///        one registration σ_px per edge (BoundarySigmaM × px per metre) and one segmentation σ_seg per mask edge (Existence.MaskSegSigmaPx).
///   φ = Existence.MaskFragmentProb.   σ_seg and φ are PROVISIONAL — flagged for live measurement.
/// Returns Λ = p(y | door) / p(y | clutter) > 0: a mask the size the door predicts is evidence it is the door's, a mask TALLER than the door
/// can be is evidence it is not, a SHORTER one is a possible fragment and never a miss (Λ stays above φ·(density of a fragment)·ln H).
/// 1 (no information) when the extent is unknown or the door projects no rows. association_weight turns Λ into the posterior responsibility.
[[nodiscard]] double mask_extent_lr_of(double y, double s2, double image_h, double fragment_prob);
[[nodiscard]] float mask_extent_lr(const FrameDetection& d, const rc::DoorFitState& th, const Mat4d& room_T_cam, const CameraSpec& spec,
                                   const MaskCells* cells, float h_sd_m, float boundary_sigma_m, float seg_sigma_px, float fragment_prob);

/// What every place shares on one fresh frame.
struct ExistenceFrame
{
    const ExistenceScene& scene;                 // the ZED scene: camera pose, intrinsics, packet, room, other doors
    const rc::DoorConfig& cfg;
    const DetectorTable& det;
    bool zed_ran = false;                        // a fresh mask packet: the ZED detector processed a frame
    bool ricoh_ran = false;                      // a fresh ricoh frame in the packet AND a ricoh model + mount
    // A fresh ricoh frame with NO ricoh model or mount (a v3/v4 tape, a graph without the node): its detections still count as hits —
    // a detection proves the door was reportable, and q cancels in a hit's ratio (R9) — but nothing is a miss (q → 0⁺: exactly 0,
    // Review Focus 4). room_T_ricoh is then the body pose (the best origin known).
    bool ricoh_hits_only = false;
    std::optional<Mat4d> room_T_ricoh;
    std::optional<CameraSpec> zed_spec, ricoh_spec;
    const rc::edges::PreparedFrame* rgb = nullptr;   // a fresh RGB frame (nullptr ⇒ no geometry this cycle)
    std::optional<Mat6d> rt_cov;
    bool geometry_may_refute = false;            // Existence.GeometryMayRefute (§8.5: false until benched)
    float geo_mu1_sd = 2.0f;                     // μ1 = μ0 + geo_mu1_sd · s (★STARTING VALUE, fixed in-session; refit offline)
    float rotation_w = 1.0f;                     // what a frame taken at this camera turn rate can say (rotation_reliability): joins kappa, for hits and misses alike
    std::span<const FrameDetection> dets;        // this frame's door detections (association weights)
    // the modelled non-door objects (the cycle's foreign claims, DoorCore::claims_): with Existence.ObjectConfusion, each camera's view of
    // a place is hidden by them in the share o and confused by them at the rate c (object_confusion.h). Empty = no term (today's arithmetic).
    std::span<const rc::exclusion::Claim> objects;
    // ── the leaf-depth channel (frame_depth_model.h): the ZED depth frame in metres (CV_32F, NaN = no return) and its scale against the
    //    RGB pixels the probe projects into. nullptr or empty ⇒ no leaf-depth term this cycle. Its own depth half: a fresh depth frame
    //    (the RGB generation counts frames, the depth plane is staged with it).
    const cv::Mat* depth = nullptr;
    // the ZED packet's mask cells (door / occluder), built once per frame on first use and shared by every place
    mutable std::optional<MaskCells> cells_cache;
    [[nodiscard]] const MaskCells& zed_cells() const
    {
        if (not cells_cache) cells_cache = build_mask_cells(scene.pkt, MaskScope::ZedOnly);   // the ZED's pixels only (review I3)
        return *cells_cache;
    }
    // ★fix 2 (owner 12-13): the panel-front masks of this frame (object_confusion.h is_panel_front), cell -> the class prior's mean (one cause
    //  per cell: the largest), per camera scope; built once per frame on first use
    mutable std::optional<std::unordered_map<std::int64_t, float>> panel_zed_cache, panel_ricoh_cache;
    [[nodiscard]] const std::unordered_map<std::int64_t, float>& panel_cells(bool zed) const;
    float depth_scale_x = 1.0f, depth_scale_y = 1.0f;
    std::int64_t t_wall_ms = 0;                  // the cycle's wall clock: ages the leaf posterior the depth channel reads (leaf_p_open_aged)
    std::function<void(const cv::Point2f&, int)> note_depth_point;   // the input recorder: a depth pixel (and its reach) the channel read
    std::function<void(const std::vector<cv::Point>&)> note_poly;   // the input recorder: a polygon the geometry channel read
};

/// One frame of one camera joining one view: what etc/door_views_log.csv carries (tools/fit_detector_envelopes.py groups the
/// rows by (door, camera, view_id) into one trial per view) and what the detector learner counts.
struct ViewRow
{
    int camera = 0;            // 0 zed, 1 ricoh
    int view_id = -1;
    float q = 0.f, fill_h = 0.f, fill_v = 0.f, vis = 0.f, kappa = 0.f, aspect = 0.f;   // THIS frame's
    float hit = 0.f;           // THIS frame's association weight (0 = a miss) — the same frame as q / fill / vis
    bool q_known = true;       // false: a ricoh frame with no model (q → 0⁺): logged, never a learning trial
    float sup_x = std::numeric_limits<float>::quiet_NaN(), sup_l = std::numeric_limits<float>::quiet_NaN();   // camera == 2 (`support`): the fit's x and ℓ_sup(x)
};

/// The leaf face's projected contour + its controls in the ZED (the construction the old silhouette probe used, moved
/// out so the geometry channel runs with no mask at all). Empty face ⇒ not measurable from here.
[[nodiscard]] rc::edges::ContourSet leaf_contour(const ExistenceScene& sc, const rc::DoorFitState& inst);

/// The association weight of this frame's detections of source `sensor` to a place at xy with position variance `var`:
/// κ · max over gated detections of w · exp(−½ m²) (m² ≤ Tracker.GateMahalanobis), 0 if none. κ carries the pose: under a
/// lost pose a detection is about this place only in proportion to the image overlap (Review Focus 1).
/// `extent` (optional): a per-detection likelihood ratio Λ (mask_extent_lr for this door and camera); the detection's weight w is read as
/// the prior probability it is this door's and becomes the posterior w Λ / (w Λ + 1 − w) — Bayes, never 0 for w > 0.
[[nodiscard]] float association_weight(std::span<const FrameDetection> dets, int sensor, const Vec2f& xy, float var,
                                       float kappa, const rc::DoorConfig& cfg,
                                       const std::function<float(const FrameDetection&)>& extent = {});

/// One `open` claim's evidence for the door's existence (clean5: 18 attempts at a phantom and L never moved). `requested`: our open request went out for
/// this claim. `no_door_here`: the request could not go out because nothing that can be opened is at this place. `satisfied`: the door was SEEN open.
/// An attempt the body never got to make (the claim ended unreachable with no request) says nothing about the door. One likelihood ratio, both ways.
[[nodiscard]] inline float open_attempt_llr(bool requested, bool no_door_here, bool satisfied, float llr)
{
    if (requested and satisfied) return llr;
    if (not satisfied and (requested or no_door_here)) return -llr;
    return 0.0f;
}

/// One frame into one place. `self_sensor` ≥ 0 forces the hit weight of that sensor to κ · self_w (a candidate's own detection,
/// self_w its reliability).
/// Returns the trace (NaN for every channel that did not run) and appends the touched views' rows.
ExistenceTrace observe_place(PlaceBelief& b, const rc::DoorFitState& theta, const ExistenceFrame& fr, int visit,
                             float actuation_llr, std::vector<ViewRow>* rows, int self_sensor = -1, float self_w = 0.f,
                             std::optional<FitSupport> support = std::nullopt, std::optional<LidarOpening> lidar = std::nullopt);

/// The structural prior of θ in this room (place_prior.h). `doors_on_wall_before`: how many doors were on θ's wall before it.
/// The size is scored on the FITTED width/height with their posterior sds (a candidate: what the fit will make of its blob) under
/// `size`, the door fit's own width/height prior (one size prior for one quantity, place_prior.h). `aperture_sd`: the sd of θ's
/// aperture position along the wall normal (the band term is the marginal over it, place_prior.h). `jamb_sd_lo` / `jamb_sd_hi`: the
/// sds of θ's two jambs ALONG the wall — the extent term (the aperture inside its wall segment, door_wall_support.h) is the
/// marginal over them; the segment is door_wall_extent's on a promoted outline, none on a proto frontier. `height_meas`: the height
/// the size term scores (with `height_sd`) when finite, else θ's — a candidate measures none and takes its place's remembered one
/// (PlaceTable::remembered_height). `rates` (one-model; null = the integer rule on `doors_on_wall_before`): the per-wall rates, with
/// `r_others` the other doors' existence probabilities on θ's wall (wall_base_rate.h).
[[nodiscard]] PlacePrior prior_of(const rc::DoorFitState& theta, const std::vector<Vec2f>& polygon, bool proto,
                                  const rc::door::RoomBand& band, int doors_on_wall_before, float width_sd, float height_sd,
                                  bool size_resolved, const SizePrior& size, float aperture_sd,
                                  float jamb_sd_lo = 0.0f, float jamb_sd_hi = 0.0f,
                                  float height_meas = std::numeric_limits<float>::quiet_NaN(),
                                  const WallRates* rates = nullptr, std::span<const float> r_others = {});

/// The wall group (place_prior.h wall_groups) θ's aperture lies on: the group of the polygon edge nearest to it; -1 = none.
[[nodiscard]] int wall_of(const Vec2f& xy, const std::vector<Vec2f>& polygon, const std::vector<int>& groups);

/// A pending candidate's θ: the typical door (`height` = the fit's height prior, leaf shut) at the blob, along the nearest wall,
/// with the blob's measured width (its extent along that wall). With no polygon the blob's own principal direction is the wall.
[[nodiscard]] rc::DoorFitState typical_door_at(const Vec2f& xy, float width, float height, const std::vector<Vec2f>& polygon);

/// ★DETECTOR RATES ARE FIXED WITHIN A SESSION (Task 8 fix round 3, ruling): update_existence and decide use the door_detectors.csv
/// values unchanged. In-session, a phantom's misses are explained equally by "door absent" and "hit rate low" — not identifiable from
/// one robot's few trials on uncertain doors — so the rates are learned OFFLINE, across sessions, by tools/fit_detector_envelopes.py
/// from the per-view rows (etc/door_views_log.csv). Nothing here learns them.

}  // namespace rc::door::core
