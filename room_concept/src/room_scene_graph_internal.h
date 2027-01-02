// Internal stateless constants and helpers shared across RoomSceneGraph translation units.
#pragma once

#include <Eigen/Geometry>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace rc::room_sg_detail
{
// The intentions this agent produces (one node each). Other has_intention children of a room
// belong to other producers and are never deleted here.
inline constexpr std::array<const char*, 2> kOwnIntentions{"afford_room", "afford_calib"};

    inline std::int64_t steady_ms()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    inline float angle_of(const Eigen::Affine2f& T) { return std::atan2(T.linear()(1, 0), T.linear()(0, 0)); }
    inline float wrap_pi(float a) { return std::atan2(std::sin(a), std::cos(a)); }
} // namespace rc::room_sg_detail
