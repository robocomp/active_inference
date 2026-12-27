#pragma once
#include <dsr/api/dsr_api.h>

// Same-frame records on skeleton: frame, tracker, quality, 384 unit-vector components.
REGISTER_TYPE(skeleton_dinov3_s16, std::vector<float>, false)
// Independent wire format preserves compatibility with DINO-only readers.
// Frame, tracker, then upper, lower and footwear histograms (64 bins each).
REGISTER_TYPE(skeleton_region_hs, std::vector<float>, false)
