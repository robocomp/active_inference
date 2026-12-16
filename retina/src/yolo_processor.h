#pragma once

#include "yolo_seg_detector.h"   // SegDetection + YoloSegDetector (ONNX engine)
#include "self_body_mask.h"      // rc::SelfBodyModel / SelfBodyView — label-independent self-body explaining-away

#include <opencv2/opencv.hpp>

#include <optional>
#include <string>
#include <vector>

// 360-panorama detection config (YoloProcessor::detect_segmentation_360). Free-standing, not nested
// in YoloProcessor: a default *argument* referencing a nested class's own default *member*
// initializers can't be evaluated before the enclosing class is complete (GCC rejects it outright).
struct Detection360Config
{
    int   n_strips   = 3;
    int   overlap_px = 80;    // circular-padded margin so a seam-straddling object survives whole
    float merge_iou  = 0.5f;  // cross-strip box IoU above which two strips' boxes are the same object
    // SELECTIVE PASS: run only these strip indices this frame. EMPTY = all of them (the original
    // behaviour, and what every non-scheduled caller gets). The panorama is a 360° field of view of
    // which the robot can act on very little at a time, so segmenting all of it every frame spends the
    // component's single largest GPU block — 32 ms measured, 52% of the ricoh worker — re-describing
    // mostly-unchanged scenery. Whoever schedules decides WHICH; this only makes "some" expressible.
    std::vector<int> strips;
};

class YoloProcessor
{
public:
    struct Config
    {
        std::string model_path = "yolo11-seg.onnx";
        float conf_thresh = 0.25f;
        float iou_thresh = 0.45f;
        int input_size = 640;
        bool use_gpu = true;
        bool use_trt = true;
        int mask_erode_kernel = 2;
        // ── SELF-BODY (label-independent; see self_body_mask.h) ──────────────────────────────────────
        // The robot's body explains the mask pixels that land on it, whatever YOLO named them. Used whenever
        // detect_segmentation() is handed a view (ZED frame with depth + the body←zed mount); the 2-D tray
        // polygon below is then NOT applied. An invalid model (empty footprint) disables it.
        rc::SelfBodyModel self_body;
        // ── LEGACY tray filter: the FALLBACK when no view is available (mount unresolved at startup) ───
        bool mask_tray = true;
        int tray_mask_ref_width = 1280;
        int tray_mask_ref_height = 720;
        std::vector<cv::Point> tray_mask_polygon_px;
        // Drop a whole detection when its rectangular ROI (bbox) intersects the tray region and the
        // overlap covers at least this fraction of the bbox area. 0 ⇒ drop on ANY intersection
        // (strongest — the tray is circular but ROIs are rectangular, so any touch is suspect).
        float tray_drop_fraction = 0.0f;
        std::vector<std::string> accepted_labels;
        // Second-best recovery: if a detection's TOP class is NOT accepted but its runner-up class IS, and
        // the two are within this confidence margin, relabel the detection to the runner-up instead of
        // dropping it. 0 ⇒ OFF (top-class-only whitelist, the classic behaviour).
        float second_best_margin = 0.0f;
        bool verbose_debug = false;
    };

    YoloProcessor() = default;

    void configure(const Config& config);

    // `self_body`: the frame's depth + body←camera mount. Given (and Config::self_body valid) ⇒ the robot's body
    // explains its own pixels for EVERY label; null ⇒ the legacy table-only tray polygon (startup fallback).
    std::vector<SegDetection> detect_segmentation(const cv::Mat& rgb_frame,
                                                  const rc::SelfBodyView* self_body = nullptr);
    // Runs detection on the given frame and applies postprocess (label normalization, accepted-label
    // filtering, same-label dedup, self-body / tray suppression). detect_segmentation forwards here.
    std::vector<SegDetection> detect_segmentation_on(const cv::Mat& rgb_frame,
                                                     const rc::SelfBodyView* self_body = nullptr);
    // 360-panorama detection: splits a wide equirectangular/cylindrical frame into n_strips vertical
    // strips (mitigates the aspect-ratio distortion of squashing e.g. 1920x960 straight to 640x640),
    // runs the SAME model/session on each, and merges duplicate detections across strip seams. Output
    // boxes are in FULL-PANORAMA pixel coordinates (column canonicalized into [0, panorama width)).
    // No tray-phantom suppression (that's calibrated to the zed camera's mount, not applicable here).
    std::vector<SegDetection> detect_segmentation_360(const cv::Mat& panorama_rgb,
                                                       const Detection360Config& cfg = Detection360Config{});
    cv::Mat compose_detection_canvas(const cv::Mat& rgb_frame,
                                     const std::vector<SegDetection>& detections) const;

    // Near-miss probe passthrough (see YoloSegDetector::NearMiss). Enabled by a floor > 0; the detections
    // it exposes are the ones this frame threw away for being under the confidence threshold, which is the
    // difference between "the object is not there" and "the detector nearly fired".
    void set_probe_floor(float f) { if (detector_) detector_->set_probe_floor(f); }
    [[nodiscard]] std::vector<YoloSegDetector::NearMiss> near_misses() const
    { return detector_ ? detector_->last_near_misses() : std::vector<YoloSegDetector::NearMiss>{}; }
    [[nodiscard]] const std::vector<std::string>& detector_class_names() const
    { static const std::vector<std::string> none; return detector_ ? detector_->class_names() : none; }

private:
    std::vector<cv::Point> get_tray_mask_polygon(const cv::Size& image_size) const;
    std::string normalize_yolo_label(const std::string& label) const;
    bool is_accepted_yolo_label(const std::string& label) const;
    // Label-normalize + accepted-label filter + same-label dedup + target-mask erode. Shared by the zed path
    // (which then ALSO applies self-body / tray-phantom suppression) and the ricoh strip path (which does not —
    // different camera mount, neither the zed view nor the tray polygon applies).
    void normalize_filter_and_erode(std::vector<SegDetection>& detections) const;
    void postprocess_yolo_detections(std::vector<SegDetection>& detections,
                                     const rc::SelfBodyView* self_body) const;
    [[nodiscard]] std::vector<SegDetection> detect_on_strip(const cv::Mat& rgb_strip) const;

    Config config_;
    std::optional<YoloSegDetector> detector_;

    // Cached rasterized tray polygon (image-sized 8UC1, 255 inside the tray). Rebuilt only when the
    // image size changes. Used by postprocess to erase tray-region pixels from every detection mask.
    mutable cv::Mat  tray_mask_cache_;
    mutable cv::Size tray_mask_cache_size_{0, 0};
};
