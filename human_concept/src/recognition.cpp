#include "recognition.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace rc::human
{
void Recognition::update(double t, const KpArray& points,
                         const std::optional<std::array<float,NUM_KP>>& confidence, float threshold)
{
    using namespace KP;
    using V = Eigen::Vector3f;
    auto valid = [&](int i) {
        return points.row(i).allFinite() && (!confidence ||
            (std::isfinite((*confidence)[i]) && (*confidence)[i] >= threshold));
    };
    auto joint = [&](int i) -> V { return points.row(i).transpose(); };
    if (!valid(R_HIP) || !valid(L_HIP)) { *this = {}; return; }
    const V hip = .5f*(joint(R_HIP)+joint(L_HIP));
    if (!window.empty())
    {
        const double dt = t-window.back().time;
        if (dt <= 0 || dt > .75 || (hip-window.back().pelvis).norm() > .25 + 3*dt)
            *this = {};
    }
    const bool feet = valid(R_ANKLE) && valid(L_ANKLE);
    V separation = V::Constant(NAN);
    if (feet) separation = joint(R_ANKLE)-joint(L_ANKLE);
    const double dt = window.empty() ? 0 : t-window.back().time;
    window.push_back({t,hip,separation});
    while (t-window.front().time > 1.2) window.pop_front();

    // Compare with a recent baseline for transitions. Require alternating foot
    // order along the direction of travel before calling translation walking.
    motion = "unknown";
    speed = -1;
    const auto& start = window.front();
    const double elapsed = t-start.time;
    if (elapsed >= .4 && window.size() >= 3)
    {
        const V delta = hip-start.pelvis;
        const auto xy = delta.head<2>();
        speed = xy.norm()/elapsed;
        if (std::abs(delta.z()) > .18 && speed < .35)
            motion = delta.z() > 0 ? "rising" : "lowering";
        else if (speed < .12) motion = "stationary";
        else if (speed > .22)
        {
            bool left = false, right = false;
            for (const auto& sample : window)
            {
                const float stride = sample.feet.head<2>().dot(xy.normalized());
                left |= stride < -.12f;
                right |= stride > .12f;
            }
            motion = left && right ? "walking" : "moving";
        }
    }

    // Features use the optimized room-frame skeleton, gated by observed joint support.
    std::array<float,7> evidence{0,0,0,0,0,0,1};
    const V torso = joint(NECK)-hip;
    if (valid(NECK) && torso.norm() > .15f)
    {
        const float tilt = std::atan2(torso.head<2>().norm(), torso.z())*180/std::numbers::pi_v<float>;
        auto bell = [](float deviation, float width) {
            return std::exp(-.5f*std::pow(deviation/width,2.f));
        };
        float support = 0;
        for (auto [h,k,a] : {std::tuple{R_HIP,R_KNEE,R_ANKLE},std::tuple{L_HIP,L_KNEE,L_ANKLE}})
        {
            if (!valid(k) || !valid(a)) continue;
            const V thigh = joint(h)-joint(k), shin = joint(a)-joint(k);
            const float length = thigh.norm()+shin.norm();
            if (thigh.norm()<.1 || shin.norm()<.1 || length>1.6) continue;
            const float knee = std::acos(std::clamp(thigh.normalized().dot(shin.normalized()),-1.f,1.f))
                               *180/std::numbers::pi_v<float>;
            const float height = (hip.z()-joint(a).z())/length;
            const float upright = bell(tilt,25);
            evidence[0] += upright*bell(knee-180,23)*bell(height-1,.17);
            evidence[1] += upright*bell(knee-90,23)*bell(height-.5,.16)*bell(thigh.z()/length,.16);
            evidence[2] += bell(tilt-90,18)*bell(height,.22);
            evidence[3] += bell(tilt-30,32)*bell(knee-48,24)*bell(height-.32,.18);
            evidence[4] += bell(tilt-65,22)*bell(knee-170,24)*bell(height-.95,.2);
            evidence[5] += upright*bell(joint(k).z()/length,.12)*bell(height-.5,.18);
            ++support;
        }
        evidence[6] = support == 0 ? 1.f : .12f*support;
    }
    const float sum = std::accumulate(evidence.begin(),evidence.end(),0.f);
    const float gain = dt == 0 ? 1.f : 1.f-std::exp(-dt/.22);
    for (size_t i=0; i<scores.size(); ++i)
        scores[i] += gain*(evidence[i]/sum-scores[i]);
    constexpr const char* labels[]{"standing","sitting","lying","crouching","bending","kneeling","unknown"};
    const auto best = std::max_element(scores.begin(),scores.end());
    posture = *best >= .5f ? labels[best-scores.begin()] : "unknown";
}
}
