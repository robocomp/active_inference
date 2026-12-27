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

// Where the person is believed to be at human_track_stamp_ms, seen or predicted: x, y, vx, vy, cov_xx, cov_xy, cov_yy.
// Metres and seconds, room frame. NOT an observation: a memory of the person must never store it.
REGISTER_TYPE(human_track_state, std::vector<float>, false)
REGISTER_TYPE(human_track_stamp_ms, std::uint64_t, false)
// Probability that the person can still be found by looking. Below 0.5 "gone" is the more probable.
REGISTER_TYPE(human_here_p, float, false)
