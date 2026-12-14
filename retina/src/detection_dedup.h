#pragma once

// ─── ONE OBJECT, ONE MASK: same-label dedup AFTER label normalisation ────────────────────────────────────────────
//
// ★WHY. The household vocabulary carries synonyms (desk / coffee table / dining table → "table", tv / monitor →
// "monitor"), and nothing upstream of normalisation can see that two of them are the same claim:
//   * the end2end (yolo26) head emits rows over (anchor, class) pairs and retina runs NO NMS on it, so one anchor
//     scored for two synonyms comes out as two rows with the SAME box and the SAME mask coefficients;
//   * the legacy class-wise NMS compares RAW class ids, so desk and coffee table never suppress each other.
// Measured on the tourDY dump (retina/etc/zed_frames, 1065 frames): 215 same-normalised-label pairs with different
// raw ids, every one of them at mask IoU EXACTLY 1.0 (the other 37 such pairs are separate objects at IoU ~0, none
// in between); the round dining table alone was published twice in 145 of 307 frames. Every downstream concept agent
// scores masks one by one, so a duplicate is the same evidence counted twice.
// The end2end path also duplicates ONE raw class: 4 identical pairs and 26 at mask IoU > 0.95 (toilet 0.856/0.825,
// radiator, nightstand, chair …) — it is not NMS-free in practice with this open-vocabulary head.
//
// THE MERGE. Within one normalised label, greedy by confidence (the same order NMS uses): a detection whose mask
// overlaps an already-kept one above the overlap level is the same object read again. It is not dropped as noise —
// it is folded into the kept detection:
//   * confidence = max, NOT a noisy-OR. The two scores are two readouts of ONE image region by one network; treating
//     them as independent evidence (1-(1-p)(1-q)) is exactly the double counting this removes.
//   * the weaker reading's class becomes the kept mask's RUNNER-UP (second_class_id/label/confidence) when it beats
//     the current one: a synonym duplicate IS "another class for the same mask", which is what that slot means.
//   * the kept mask is the stronger detection's own (identical in the synonym case; growing it to the union would
//     publish pixels neither reading claimed with its full confidence).
//
// ⚠FLAGGED OVERLAP LEVEL. "Same object" is decided by mask IoU > `same_object_iou`, and the caller passes the
// EXISTING Yolo.iou_thresh (0.45, the level the legacy NMS already uses for "overlapping same-class boxes"), so no
// new constant enters and both inference paths now apply one rule. Why a level at all: the case to catch is the
// identical mask (IoU = 1.0), which any value < 1 catches; but the end2end same-class duplicates form a continuum
// (0.4 … 1.0 in the dump), and no generative model of "two readouts of one object" is available here that would
// separate a re-read from a genuinely distinct overlapping object without its own free parameter (a boundary-jitter
// width). In the dump every same-label pair above 0.45 is a re-read or a part inside its whole; pairs of distinct
// objects (adjacent cups/bottles) sit at 0.06–0.23.
//
// Pure OpenCV/STL, ONNX-free: unit-tested in retina/tests/test_seg_postprocess.cpp.

#include "seg_detection.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace rc
{

// Pixel IoU of two detections' masks (0 when either is empty or they differ in size). Only the bbox union is
// visited: a mask is frame-sized but zero outside its bbox.
inline float mask_iou(const SegDetection& a, const SegDetection& b)
{
    if (a.mask.empty() or b.mask.empty() or a.mask.size() != b.mask.size()
        or a.mask.type() != CV_8UC1 or b.mask.type() != CV_8UC1)
        return 0.0f;
    const cv::Rect frame(0, 0, a.mask.cols, a.mask.rows);
    const cv::Rect ra = a.bbox & frame, rb = b.bbox & frame;
    if ((ra & rb).area() <= 0)
        return 0.0f;
    const cv::Rect roi = ra | rb;
    const cv::Mat ma = a.mask(roi) > 127, mb = b.mask(roi) > 127;
    const double inter = cv::countNonZero(ma & mb);
    if (inter <= 0.0)
        return 0.0f;
    const double uni = cv::countNonZero(ma | mb);
    return uni > 0.0 ? static_cast<float>(inter / uni) : 0.0f;
}

// Fold same-NORMALISED-label re-reads of one object into one detection (see the header). Survivors come out in
// descending confidence. Returns how many detections were folded away.
inline std::size_t merge_same_label_duplicates(std::vector<SegDetection>& dets, float same_object_iou)
{
    if (dets.size() < 2)
        return 0;
    std::vector<std::size_t> order(dets.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order, [&](std::size_t i, std::size_t j) { return dets[i].confidence > dets[j].confidence; });

    std::vector<SegDetection> kept;
    kept.reserve(dets.size());
    for (const std::size_t i : order)
    {
        SegDetection& d = dets[i];
        const auto host = std::ranges::find_if(kept, [&](const SegDetection& k)
        { return k.label == d.label and mask_iou(k, d) > same_object_iou; });
        if (host == kept.end())
        {
            kept.push_back(std::move(d));
            continue;
        }
        // Combine, don't drop: the weaker reading is the stronger mask's runner-up if it beats the one it has.
        if (d.class_id != host->class_id and d.confidence > host->second_confidence)
        {
            host->second_class_id   = d.class_id;
            host->second_label      = d.raw_label.empty() ? d.label : d.raw_label;
            host->second_confidence = d.confidence;
        }
    }
    const std::size_t folded = dets.size() - kept.size();
    dets = std::move(kept);
    return folded;
}

} // namespace rc
