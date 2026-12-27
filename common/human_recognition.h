#pragma once
#include <dsr/api/dsr_api.h>

// Attributes on WM person nodes. Wire types use standard DSR primitives.
REGISTER_TYPE(human_posture, std::string, false)
REGISTER_TYPE(human_posture_scores, std::vector<float>, false)
REGISTER_TYPE(human_motion, std::string, false)
REGISTER_TYPE(human_speed_mps, float, false)

// Seven metres-valued lengths. Zero marks insufficient observation support.
// Upper arm, forearm, thigh, calf, full shoulder width, full hip width, torso.
REGISTER_TYPE(human_bones_m, std::vector<float>, false)
