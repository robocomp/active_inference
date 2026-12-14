#pragma once

// One instance-segmentation detection (YOLO-seg or a semantic-derived component). Split out of
// yolo_seg_detector.h so the post-processing that only needs the struct (label dedup, self-body
// explaining-away — see detection_dedup.h / self_body_mask.h) compiles and unit-tests WITHOUT ONNX Runtime.

#include "mask_segmenter.h"
#include <opencv2/core.hpp>

#include <string>

struct SegDetection
{
    cv::Rect bbox;
    int class_id;
    std::string label;
    float confidence;
    cv::Mat mask;
    // Runner-up class for the same mask (argmax #2). Lets a downstream whitelist recover a detection whose
    // TOP class is rejected but whose 2nd is accepted and within a small confidence margin. -1/"" if none
    // (e.g. end2end models emit a single class per row, so no runner-up is available — but a synonym
    // duplicate merged by rc::merge_same_label_duplicates lands here: it IS another class for the same mask).
    int second_class_id = -1;
    std::string second_label;
    float second_confidence = 0.f;
    // The model's own label before normalisation (tv->monitor, dining table->table, ...). Display only.
    std::string raw_label;
    // Which segmenter made this mask (yolo unless SemanticMaskStage built it). Retina-internal: read only
    // by the diagnostic mask dump, never published. Last member so positional aggregate inits still work.
    rc::MaskSegmenter segmenter = rc::MaskSegmenter::yolo;
};
