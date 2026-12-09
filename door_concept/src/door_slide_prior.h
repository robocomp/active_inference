#pragma once
// door_slide_prior.h — DU1 round 1/3: the leaf field's SLIDE PRIOR σ for one door (DoorFit::estimate_phi's nz.lat_sigma).
// A sweep sees the aperture at s + b (b = the scan's along-wall registration offset), so the slide's prior is the σ of s + b
// (rc::door::sweep_slide_var), not of s alone. One function, called by door_fit.cpp and by test_door_slide_prior.
#include "door_fit_state.h"
#include "door_opening_edges.h"
#include <cmath>
#include <optional>

namespace rc::door
{
// sensor: the sweep's sensor in the room frame (nullopt: no sweep ⇒ no range term). range_lat_per_m: Config AI2RangeNoiseLatPerM.
inline float field_slide_sigma(const rc::DoorFitState& inst, std::optional<Eigen::Vector2f> sensor, float range_lat_per_m)
{
    const Eigen::Vector2f u = inst.aperture.wall_u;
    const float chain_s = u.x() * u.x() * inst.chain_cov_xx + 2.0f * u.x() * u.y() * inst.chain_cov_xy + u.y() * u.y() * inst.chain_cov_yy;
    const float rl = sensor.has_value() ? range_lat_per_m * (inst.aperture.centre_xy() - *sensor).norm() : 0.0f;
    return std::sqrt(std::max(1e-8f, sweep_slide_var(inst.ai2_belief.covariance()(0, 0), inst.along_wall, chain_s + rl * rl)));
}
}  // namespace rc::door
