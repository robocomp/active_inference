#pragma once

// Perception-stage abstraction. A camera source produces a PerceptionFrame; a PerceptionWorker (its own
// thread) runs a configurable list of Stages on it, each filling its typed slot in a PerceptionResult.
// The result carries the frame it was computed on, so every published map pairs with its own depth /
// transform / stamp (no skew). Adding a new map = add a Stage + a PerceptionResult slot + a Publisher
// route — all localized. See RGBD_360_PERIPHERAL_DETECTION.md / the worker-thread plan.
//
// Step 1: the Stage interface + the three concrete stages (seg/pose/semantic) wrapping the existing
// processors. Not yet wired into a worker — that's step 2 (ZedYoloWorker → PerceptionWorker[stages]).

#include <genericworker.h>          // Mat::RTMat
#include <opencv2/core.hpp>

#include <atomic>
#include <cstdint>
#include <optional>
#include <vector>

#include "rgbd_data.h"              // RGBDData
#include "yolo_processor.h"         // SegDetection
#include "self_body_mask.h"         // rc::SelfBodyView
#include "yolo_human.h"            // rc::human_pose::PoseDetection
#include "yolo_semantic.h"        // rc::semantic::SemanticMap
#include "depth_processor.h"      // rc::depth::DepthMap (ricoh 360 monocular depth)
#include "graph_publisher.h"      // BearingDetection (ricoh 360 bearing channel)
#include "door_specialist.h"   // rc::doors::DoorDetection

namespace rc
{

// One camera frame ready for inference AND self-consistent publishing. Stages run on rgbd.bgr (the ZED
// rgb or the ricoh panorama); publish uses rgbd.depth + intrinsics.
struct PerceptionFrame
{
    RGBDData       rgbd;                                  // bgr + depth + intrinsics
    Mat::RTMat     room_T_sensor = Mat::RTMat::Identity();// transform pinned to `stamp`
    std::uint64_t  stamp = 0;                             // acquisition stamp
    double         azimuth_tune_rad = 0.0;                // ricoh: live yaw fine-tune (already folded into room_T_sensor)
    bool           is_360 = false;                        // equirect source → 3-strip seg / bearing publish
    // The STATIC body←sensor mount (shadow.json body→zed), for the self-body model (self_body_mask.h). Empty when
    // the graph has not resolved it yet, or for a source the model does not cover (ricoh) — the stages then fall back.
    std::optional<Mat::RTMat> body_T_sensor;
};

// The frame as the robot's body sees it (depth + intrinsics + mount), or nullopt when any of it is missing. The
// span points INTO `f.rgbd.depth`: valid only while `f` lives (a stage's run() — never stored across frames).
inline std::optional<SelfBodyView> make_self_body_view(const PerceptionFrame& f)
{
    const RGBDData& d = f.rgbd;
    if (f.is_360 or not f.body_T_sensor or d.depth.empty() or d.width <= 0 or d.height <= 0
        or d.focal_x <= 0.f or d.focal_y <= 0.f
        or d.depth.size() < static_cast<std::size_t>(d.width) * static_cast<std::size_t>(d.height))
        return std::nullopt;
    SelfBodyView v;
    v.depth  = d.depth;
    v.width  = d.width;
    v.height = d.height;
    v.fx = d.focal_x;
    v.fy = d.focal_y;
    v.cx = static_cast<float>(d.width) * 0.5f;    // the principal point GraphPublisher::upload_masks deprojects with
    v.cy = static_cast<float>(d.height) * 0.5f;
    v.body_T_cam = f.body_T_sensor->cast<float>();
    return v;
}

// Outcome of the door second-opinion channel for one frame. See door_specialist_stage.h.
struct DoorSpecialistResult
{
    bool eligible = false;   // the cheap channel produced no door mask this frame
    bool ran      = false;   // the specialist actually inferred (eligible AND not decimated away)
    std::vector<rc::doors::DoorDetection> detections;   // empty WITH ran==true is a denial
};

// Everything a worker produced for one frame. One optional slot per map type; *_fresh marks whether the
// model actually ran this frame (vs a held-last cache) so decimated publishes can gate on it.
struct PerceptionResult
{
    PerceptionFrame frame;                               // the frame these results belong to

    std::optional<std::vector<SegDetection>>                  masks;
    std::optional<std::vector<rc::human_pose::PoseDetection>> poses;
    bool                                                      poses_fresh = false;
    bool pose_measurement = false;  // cached overlays are never observations
    std::optional<rc::semantic::SemanticMap>                  semantic;
    bool                                                      semantic_fresh = false;

    // Second opinion on doors (DoorSpecialistStage). ★THREE STATES, and collapsing them loses the
    // channel's meaning: `eligible` false = the cheap channel already found a door, so nothing was
    // asked; `eligible` true with `ran` false = a silent frame the decimation skipped; `ran` true with
    // an empty list = THE SPECIALIST LOOKED AND DENIED, which must weigh as much as a confirmation or
    // the channel is a shield rather than a test.
    std::optional<DoorSpecialistResult>                       door_specialist;
    // Which panorama strips this frame actually looked at (empty = all of them, the Detection360Config
    // convention). ★Carried HERE rather than read back from the shared StripSchedule, because that
    // object is single-threaded by construction — every panorama stage runs in sequence on the one
    // ricoh worker thread — and a main-thread viewer calling current() while the worker calls advance()
    // is a plain data race on its std::vector. The result already crosses the thread boundary safely,
    // so the window travels with it.
    std::vector<int>                                          strips_looked;
    int                                                       n_strips = 0;   // strips the panorama is split into (SegStage, 360 only)
    // Camera-frame azimuth intervals [from,to] x K (rad, CCW) of the strips the detector ran (BearingStage); published
    // as mask_azimuth_windows so a consumer can tell "not looked at" from "looked, saw nothing". Empty = unknown.
    std::vector<float>                                        looked_azimuth_windows;
    std::optional<std::vector<BearingDetection>>              bearings;   // ricoh: RICOH-frame bearing per mask
    std::optional<std::vector<SegDetection>>                  refined_masks;   // SAM2-sharpened masks (subset of `masks`)
    bool                                                      refined_fresh = false;
    // Ricoh 360 monocular depth, per strip. ★NOT a continuous metric field — each strip carries its
    // own arbitrary scale (see depth_processor.h). Display-only until something anchors it.
    std::optional<rc::depth::DepthMap>                        depth;
    bool                                                      depth_fresh = false;
};

// One inference capability. Owns its own ONNX session. run() is called every frame on the worker thread
// and fills this stage's slot in `out` (fresh inference, or a held-last cache on decimated cycles).
class Stage
{
public:
    virtual ~Stage() = default;
    virtual const char* name() const = 0;
    virtual bool ready() const { return true; }
    virtual void run(const PerceptionFrame& in, PerceptionResult& out) = 0;

    // Runtime gate (e.g. the semantic viewer toggle): a disabled stage is skipped entirely, so the model
    // does NO work. Toggled from the main/UI thread, read on the worker thread — atomic.
    void set_enabled(bool on) { enabled_.store(on, std::memory_order_relaxed); }
    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }

private:
    std::atomic<bool> enabled_{true};
};

} // namespace rc
