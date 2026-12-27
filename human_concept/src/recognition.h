#pragma once
#include "human_kinematic_model.h"
#include <deque>
#include <string>

namespace rc::human
{
struct Recognition
{
    // Last entry represents unknown.
    std::array<float,7> scores{0,0,0,0,0,0,1};
    std::string posture = "unknown", motion = "unknown";
    float speed = -1;
    void update(double seconds, const KpArray& points,
                const std::optional<std::array<float,NUM_KP>>& confidence, float threshold);
private:
    struct Sample { double time; Eigen::Vector3f pelvis, feet; };
    std::deque<Sample> window;
};
}
