#include "yolo_processor.h"
#include "detection_dedup.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <format>
#include <iostream>
#include <mutex>
#include <numeric>
#include <print>
#include <stdexcept>

void YoloProcessor::configure(const Config& config)
{
    config_ = config;
    for (auto& label : config_.accepted_labels)
        label = normalize_yolo_label(label);
    std::sort(config_.accepted_labels.begin(), config_.accepted_labels.end());
    config_.accepted_labels.erase(std::unique(config_.accepted_labels.begin(), config_.accepted_labels.end()),
                                  config_.accepted_labels.end());

    detector_.emplace(config_.model_path,
                      std::vector<std::string>{},
                      config_.conf_thresh,
                      config_.iou_thresh,
                      config_.input_size,
                      config_.use_gpu,
                      config_.use_trt);

    if (config_.verbose_debug)
    {
        std::println("[YOLO] effective flags: use_gpu={} use_trt={}", config_.use_gpu, config_.use_trt);
        std::println("YOLO-seg detector ready: {}", config_.model_path);
    }
}

std::vector<SegDetection> YoloProcessor::detect_segmentation(const cv::Mat& rgb_frame,
                                                             const rc::SelfBodyView* self_body)
{
    if (rgb_frame.empty())
        return {};
    // No tray black-out: run on the clean frame; self-body pixels are explained away in postprocess.
    return detect_segmentation_on(rgb_frame, self_body);
}

std::vector<SegDetection> YoloProcessor::detect_segmentation_on(const cv::Mat& rgb_frame,
                                                                const rc::SelfBodyView* self_body)
{
    if (!detector_.has_value() || rgb_frame.empty()
        || rgb_frame.cols <= 0 || rgb_frame.rows <= 0)
        return {};

    auto detections = detector_->detect(rgb_frame, true);
    postprocess_yolo_detections(detections, self_body);
    return detections;
}

std::vector<SegDetection> YoloProcessor::detect_on_strip(const cv::Mat& rgb_strip) const
{
    if (!detector_.has_value() || rgb_strip.empty())
        return {};

    auto detections = detector_->detect(rgb_strip, true);
    normalize_filter_and_erode(detections);   // no tray-phantom drop — zed-only calibration
    return detections;
}

namespace
{
// Circular-pad columns on both sides by wrapping from the opposite edge, so a strip extracted from
// the padded image already contains its seam neighbourhood contiguously — no modular arithmetic
// needed anywhere else in the 360 pipeline (including the panorama's own 0/width wraparound seam,
// which this handles the same way as the two internal strip cuts).
cv::Mat circular_pad_columns(const cv::Mat& img, int pad)
{
    if (pad <= 0 || img.cols <= 0)
        return img;
    const int p = std::min(pad, img.cols);
    const cv::Mat left  = img(cv::Rect(img.cols - p, 0, p, img.rows));
    const cv::Mat right = img(cv::Rect(0, 0, p, img.rows));
    cv::Mat padded;
    cv::hconcat(std::vector<cv::Mat>{left, img, right}, padded);
    return padded;
}

float rect_iou(const cv::Rect& a, const cv::Rect& b)
{
    const cv::Rect inter = a & b;
    if (inter.width <= 0 || inter.height <= 0)
        return 0.0f;
    const float inter_area = static_cast<float>(inter.area());
    const float union_area = static_cast<float>(a.area() + b.area()) - inter_area;
    return union_area > 0.0f ? inter_area / union_area : 0.0f;
}

// The linear "extended" global coordinate space (see detect_segmentation_360) correctly places every
// strip EXCEPT the one wraparound pair: the last strip's tail (global >= width, wrapped-around true
// columns near 0) and the first strip's head (global < strip_w, true columns near 0) represent the
// SAME physical columns but sit ~width apart numerically — a plain rect_iou would miss that overlap.
// Try the box shifted by ±width too and take the best match; a real duplicate only ever needs one of
// the three alignments, and a full-width shift never spuriously matches an unrelated pair (object
// boxes are always far smaller than the panorama width).
float rect_iou_with_wrap(const cv::Rect& a, const cv::Rect& b, int width)
{
    float best = rect_iou(a, b);
    cv::Rect shifted = b;
    shifted.x = b.x + width;
    best = std::max(best, rect_iou(a, shifted));
    shifted.x = b.x - width;
    best = std::max(best, rect_iou(a, shifted));
    return best;
}

// Lift a strip-local segmentation mask (full panorama height, strip_px wide) back into full-panorama
// column coordinates, so a kept 360 detection carries a mask aligned with its global bbox (which the
// popup's compose_detection_canvas can then draw). The strip occupies global columns
// [global_offset, global_offset + strip_px) modulo `width`; since strip_px < width it wraps the 0/width
// seam at most once, so a single contiguous copy plus (optionally) one wrapped tail suffices.
cv::Mat lift_strip_mask_to_panorama(const cv::Mat& strip_mask, int global_offset, int width)
{
    if (strip_mask.empty() || width <= 0)
        return {};
    cv::Mat pano = cv::Mat::zeros(strip_mask.rows, width, strip_mask.type());
    const int sp = std::min(strip_mask.cols, width);
    int start = global_offset % width;
    if (start < 0) start += width;
    const int head = std::min(sp, width - start);       // columns that fit before the seam
    strip_mask(cv::Rect(0, 0, head, strip_mask.rows))
        .copyTo(pano(cv::Rect(start, 0, head, strip_mask.rows)));
    if (const int tail = sp - head; tail > 0)           // remainder wraps to column 0
        strip_mask(cv::Rect(head, 0, tail, strip_mask.rows))
            .copyTo(pano(cv::Rect(0, 0, tail, strip_mask.rows)));
    return pano;
}
} // namespace

std::vector<SegDetection> YoloProcessor::detect_segmentation_360(const cv::Mat& panorama_rgb,
                                                                  const Detection360Config& cfg)
{
    if (!detector_.has_value() || panorama_rgb.empty() || cfg.n_strips <= 0)
        return {};

    const int width = panorama_rgb.cols;
    const int strip_w = width / cfg.n_strips;
    if (strip_w <= 0)
        return {};
    const int overlap = std::clamp(cfg.overlap_px, 0, strip_w / 2);

    // padded[0] corresponds to true column (width - overlap); padded[overlap] corresponds to true
    // column 0. So a strip's global offset (true/global column that its own local column 0 maps to)
    // is `s*strip_w - overlap` — a plain linear integer, negative for the first strip and running past
    // `width` for the last, with no special-casing needed for the panorama's wraparound seam.
    const cv::Mat padded = circular_pad_columns(panorama_rgb, overlap);
    const int strip_px = strip_w + 2 * overlap;

    struct GlobalDet { SegDetection det; cv::Rect global_bbox; int global_offset; };
    std::vector<GlobalDet> all;

    for (int s = 0; s < cfg.n_strips; ++s)
    {
        // Selective pass: skip strips this frame is not looking at. Empty list = look at all of them.
        if (not cfg.strips.empty()
            and std::find(cfg.strips.begin(), cfg.strips.end(), s) == cfg.strips.end())
            continue;
        const int local_x0 = s * strip_w;
        if (local_x0 + strip_px > padded.cols)
            continue;   // width not exactly divisible by n_strips — last sliver dropped, not sliced short

        const cv::Mat strip = padded(cv::Rect(local_x0, 0, strip_px, padded.rows));
        const int global_offset = s * strip_w - overlap;

        for (auto& d : detect_on_strip(strip))
        {
            cv::Rect gbox = d.bbox;
            gbox.x += global_offset;
            all.push_back(GlobalDet{std::move(d), gbox, global_offset});
        }
    }

    // Cross-strip merge: an object can appear whole in at most two ADJACENT strips (the ones sharing
    // the overlap region it sits in), so a same-label, high-IoU box from a different strip is the same
    // physical object, not a coincidence — greedy keep-highest-confidence, same idea as normal NMS but
    // across strips instead of across raw proposals within one image.
    std::sort(all.begin(), all.end(), [](const GlobalDet& a, const GlobalDet& b)
              { return a.det.confidence > b.det.confidence; });

    std::vector<SegDetection> merged;
    for (auto& g : all)
    {
        const bool duplicate = std::any_of(merged.begin(), merged.end(), [&](const SegDetection& kept)
        {
            return kept.label == g.det.label
                && rect_iou_with_wrap(kept.bbox, g.global_bbox, width) >= cfg.merge_iou;
        });
        if (duplicate)
            continue;

        SegDetection out = std::move(g.det);
        // Lift the strip-local mask into panorama columns so it aligns with the global bbox (the popup's
        // compose_detection_canvas draws it as a silhouette). The bbox is canonicalized to [0,width) below;
        // the mask spans the whole panorama width already, so it needs no further wrap fix-up.
        out.mask = lift_strip_mask_to_panorama(out.mask, g.global_offset, width);
        out.bbox = g.global_bbox;   // extended coords for now (may be <0 or >=width); canonicalized below
        merged.push_back(std::move(out));
    }

    for (auto& d : merged)
    {
        int x = d.bbox.x % width;
        if (x < 0)
            x += width;
        d.bbox.x = x;
    }

    return merged;
}

std::vector<cv::Point> YoloProcessor::get_tray_mask_polygon(const cv::Size& image_size) const
{
    if (!config_.mask_tray || config_.tray_mask_polygon_px.size() < 3
        || image_size.width <= 0 || image_size.height <= 0
        || config_.tray_mask_ref_width <= 0 || config_.tray_mask_ref_height <= 0)
        return {};

    const float scale_x = static_cast<float>(image_size.width) / static_cast<float>(config_.tray_mask_ref_width);
    const float scale_y = static_cast<float>(image_size.height) / static_cast<float>(config_.tray_mask_ref_height);

    std::vector<cv::Point> polygon;
    polygon.reserve(config_.tray_mask_polygon_px.size());
    for (const auto& point : config_.tray_mask_polygon_px)
    {
        polygon.emplace_back(
            std::clamp(static_cast<int>(std::lround(static_cast<float>(point.x) * scale_x)), 0, image_size.width - 1),
            std::clamp(static_cast<int>(std::lround(static_cast<float>(point.y) * scale_y)), 0, image_size.height - 1));
    }

    return polygon;
}

std::string YoloProcessor::normalize_yolo_label(const std::string& label) const
{
    std::string normalized = label;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // "coffee table" / "range hood" are names in the open-vocabulary household export
    // (tools/export_yoloe_household.py); consumers key on "table" and "hood".
    if (normalized == "dining table" or normalized == "coffee table")
        return "table";
    if (normalized == "range hood")
        return "hood";
    if (normalized == "tv")
        return "monitor";
    return normalized;
}

bool YoloProcessor::is_accepted_yolo_label(const std::string& label) const
{
    if (config_.accepted_labels.empty())
        return true;

    return std::find(config_.accepted_labels.begin(), config_.accepted_labels.end(), label)
        != config_.accepted_labels.end();
}

void YoloProcessor::normalize_filter_and_erode(std::vector<SegDetection>& detections) const
{
    for (auto& detection : detections)
    {
        detection.raw_label = detection.label;
        detection.label = normalize_yolo_label(detection.label);
    }

    // Second-best recovery: before dropping a detection whose TOP class is not whitelisted, check its
    // runner-up. If the runner-up IS accepted and the two classes are within second_best_margin, adopt the
    // runner-up (label + confidence) rather than losing the mask to a near-tie misclassification. OFF at 0.
    if (config_.second_best_margin > 0.0f)
        for (auto& d : detections)
        {
            if (is_accepted_yolo_label(d.label) or d.second_class_id < 0)
                continue;
            const std::string second = normalize_yolo_label(d.second_label);
            if (is_accepted_yolo_label(second)
                and (d.confidence - d.second_confidence) <= config_.second_best_margin)
            {
                d.label      = second;
                d.class_id   = d.second_class_id;
                d.confidence = d.second_confidence;
            }
        }

    std::erase_if(detections, [&](const SegDetection& detection)
    {
        return !is_accepted_yolo_label(detection.label);
    });

    // One object, one mask: synonyms (desk / coffee table → table) and end2end re-reads of one object are
    // folded together HERE, after normalisation — the detector's NMS compares raw class ids and the end2end
    // path runs none. Same overlap level as that NMS (Yolo.iou_thresh); see detection_dedup.h.
    rc::merge_same_label_duplicates(detections, config_.iou_thresh);

    for (auto& detection : detections)
    {
        const bool is_target = detection.label == "table" || detection.label == "chair" || detection.label == "monitor";
        if (!is_target || detection.mask.empty())
            continue;

        cv::Mat eroded;
        const int kernel = std::max(1, config_.mask_erode_kernel);
        cv::erode(detection.mask, eroded, cv::Mat(), cv::Point(-1, -1), kernel);
        detection.mask = eroded;
    }
}

void YoloProcessor::postprocess_yolo_detections(std::vector<SegDetection>& detections,
                                                const rc::SelfBodyView* self_body) const
{
    normalize_filter_and_erode(detections);

    // SELF-BODY: the robot's own plate is in the bottom rows of every ZED frame and YOLOE names it whatever it
    // resembles — "bathtub", "bed", "sink", "mirror", "chair" on the tourDY dump (653 masks, every one with its
    // nearest point 0.23 m from the camera), never "table", the only label the polygon filter below looked at.
    // With depth + the mount, the body explains its pixels for EVERY label (self_body_mask.h); the detector's
    // own conf_thresh is the acceptance floor once that share is accounted for.
    if (self_body and config_.self_body.valid())
    {
        rc::explain_away_self_body(detections, config_.self_body, *self_body, config_.conf_thresh);
        return;
    }

    // LEGACY tray phantom removal — the FALLBACK when no view is available (the body←zed mount not yet
    // resolved at startup, or the self-body model disabled). What it does: a detection labelled "table" whose
    // bbox touches the hand-drawn tray polygon (Yolo.tray_mask_polygon, 1280x720 reference) by at least
    // tray_drop_fraction of the bbox (0 ⇒ any touch) is dropped whole; every other label is kept (the intent:
    // keep a bottle the robot carries on the tray). Its limits are why the model above replaced it: label-gated,
    // so the plate labelled anything else passes; and bbox-gated, so a REAL table whose box reaches the image
    // bottom is deleted. The tray raster is cached (size is fixed).
    if (config_.mask_tray)
    {
        cv::Size img;
        for (const auto& d : detections)
            if (!d.mask.empty()) { img = d.mask.size(); break; }

        if (img.width > 0 && img.height > 0 && tray_mask_cache_size_ != img)
        {
            const auto tray_poly = get_tray_mask_polygon(img);
            tray_mask_cache_ = cv::Mat();
            if (tray_poly.size() >= 3)
            {
                tray_mask_cache_ = cv::Mat::zeros(img, CV_8UC1);
                cv::fillPoly(tray_mask_cache_, std::vector<std::vector<cv::Point>>{tray_poly}, cv::Scalar(255));
            }
            tray_mask_cache_size_ = img;
        }

        if (!tray_mask_cache_.empty())
        {
            const cv::Rect img_rect(0, 0, tray_mask_cache_.cols, tray_mask_cache_.rows);
            const double drop_frac = std::clamp(config_.tray_drop_fraction, 0.0f, 1.0f);
            std::erase_if(detections, [&](const SegDetection& d) -> bool
            {
                if (d.label != "table")
                    return false;   // only the phantom the tray itself would produce

                const cv::Rect roi = d.bbox & img_rect;
                if (roi.width <= 0 || roi.height <= 0)
                    return false;

                const double inter = cv::countNonZero(tray_mask_cache_(roi));
                if (inter <= 0.0)
                    return false;   // table ROI does not touch the tray → real table, keep

                const double bbox_frac = inter / (static_cast<double>(roi.width) * roi.height);
                return bbox_frac >= drop_frac;   // tray phantom → drop bbox + label + mask
            });
        }
    }
}

cv::Mat YoloProcessor::compose_detection_canvas(const cv::Mat& rgb_frame,
                                                const std::vector<SegDetection>& detections) const
{
    cv::Mat canvas;
    cv::cvtColor(rgb_frame, canvas, cv::COLOR_RGB2BGR);

    static const std::array<cv::Scalar, 20> palette = {{
        {220, 20, 60}, {119, 11, 32}, {0, 0, 142}, {0, 0, 230}, {106, 0, 228},
        {0, 60, 100}, {0, 80, 100}, {0, 0, 192}, {250, 170, 30}, {100, 170, 30},
        {220, 220, 0}, {175, 116, 175}, {250, 0, 30}, {165, 42, 42}, {255, 77, 255},
        {0, 226, 252}, {182, 182, 255}, {0, 82, 0}, {120, 166, 157}, {110, 76, 0},
    }};

    for (const auto& detection : detections)
    {
        const cv::Scalar& color = palette[static_cast<std::size_t>(detection.class_id) % palette.size()];

        if (!detection.mask.empty())
        {
            // ★Blend inside the bbox, not over the whole frame. A mask is frame-sized but zero outside
            // its bbox, and the full-frame version cost O(frame) PER DETECTION (a colour layer, a
            // threshold, a blend, a contour trace): on the ricoh panorama with the echo cache redrawing
            // every strip's detections it took the render tick to 142 ms (7 Hz) and starved compute(),
            // which shares the Qt thread. The full frame is still used when the bbox leaves the canvas —
            // a 360 detection wrapping the seam has mask pixels outside its (unwrapped) bbox.
            const cv::Rect frame_rect(0, 0, canvas.cols, canvas.rows);
            const bool roi_ok = detection.mask.size() == canvas.size()
                and (detection.bbox & frame_rect) == detection.bbox and detection.bbox.area() > 0;
            const cv::Rect roi = roi_ok ? detection.bbox : frame_rect;
            cv::Mat canvas_roi = canvas(roi);

            cv::Mat mask_bin;
            cv::threshold(detection.mask(roi), mask_bin, 127, 255, cv::THRESH_BINARY);
            cv::Mat blended;
            cv::addWeighted(canvas_roi, 0.55, cv::Mat(canvas_roi.size(), CV_8UC3, color), 0.45, 0.0, blended);
            blended.copyTo(canvas_roi, mask_bin);

            std::vector<std::vector<cv::Point>> contours;
            cv::findContours(mask_bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            cv::drawContours(canvas_roi, contours, -1, color, 1, cv::LINE_AA);
        }

        cv::rectangle(canvas, detection.bbox, color, 2);

        const std::string text = std::format("{} {:.2f}", detection.label, detection.confidence);
        const int font = cv::FONT_HERSHEY_SIMPLEX;
        const double scale = 0.65;
        const int thickness = 2;
        int baseline = 0;
        const cv::Size text_size = cv::getTextSize(text, font, scale, thickness, &baseline);

        const int label_pad = 4;
        const int box_x0 = std::clamp(detection.bbox.x, 0, std::max(0, canvas.cols - 1));
        const int box_y0 = std::clamp(detection.bbox.y, 0, std::max(0, canvas.rows - 1));
        const int label_w = std::min(canvas.cols, text_size.width + 2 * label_pad);
        const int label_h = text_size.height + baseline + 2 * label_pad;
        const bool place_above = box_y0 >= label_h;
        const int label_x0 = std::clamp(box_x0, 0, std::max(0, canvas.cols - label_w));
        const int label_y0 = place_above ? (box_y0 - label_h) : std::min(box_y0 + 2, std::max(0, canvas.rows - label_h));
        const cv::Rect label_rect(label_x0, label_y0, label_w, std::min(label_h, canvas.rows - label_y0));

        cv::rectangle(canvas, label_rect, color, cv::FILLED);
        cv::putText(canvas, text,
                    cv::Point(label_rect.x + label_pad, label_rect.y + label_rect.height - baseline - label_pad),
                    font, scale, cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
    }

    return canvas;
}
