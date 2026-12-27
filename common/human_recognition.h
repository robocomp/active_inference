#pragma once
#include <dsr/api/dsr_api.h>

// Attributes on WM person nodes. Wire types use standard DSR primitives.
REGISTER_TYPE(human_posture, std::string, false)
REGISTER_TYPE(human_posture_scores, std::vector<float>, false)
REGISTER_TYPE(human_motion, std::string, false)
REGISTER_TYPE(human_speed_mps, float, false)
