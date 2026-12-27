#include "person_track.h"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace rc::human
{
// Exact discretisation of dx = v dt, dv = -v/T dt + noise, whose velocity has stationary spread speed_sigma.
PersonTrack::Step PersonTrack::step(double dt) const
{
    dt = std::max(dt, 0.);
    const double T = p_.speed_memory_s, var = static_cast<double>(p_.speed_sigma) * p_.speed_sigma;
    const double a = std::exp(-dt / T);
    const auto I = Eigen::Matrix2d::Identity();
    Step s{.F = Eigen::Matrix4d::Identity(), .Q = Eigen::Matrix4d::Zero()};
    s.F.topRightCorner<2, 2>() = T * (1. - a) * I;
    s.F.bottomRightCorner<2, 2>() = a * I;
    s.Q.topLeftCorner<2, 2>() = std::max(0., var * T * T * (2. * dt / T - 3. + 4. * a - a * a)) * I;
    s.Q.topRightCorner<2, 2>() = var * T * (1. - a) * (1. - a) * I;
    s.Q.bottomLeftCorner<2, 2>() = s.Q.topRightCorner<2, 2>();
    s.Q.bottomRightCorner<2, 2>() = var * (1. - a * a) * I;
    return s;
}

void PersonTrack::observe(double t, const Eigen::Vector2f& xy, const Eigen::Matrix2f& R)
{
    if (not std::isfinite(t) or not xy.allFinite() or not R.allFinite()) return;
    if (started_ and t <= t_state_) return;
    const Eigen::Vector2d z = xy.cast<double>();
    if (not started_)
    {
        x_ << z, 0., 0.;
        P_.setZero();
        P_.topLeftCorner<2, 2>() = R.cast<double>();
        P_.bottomRightCorner<2, 2>() = static_cast<double>(p_.speed_sigma) * p_.speed_sigma * Eigen::Matrix2d::Identity();
    }
    else
    {
        const auto [F, Q] = step(t - t_state_);
        x_ = F * x_;
        P_ = F * P_ * F.transpose() + Q;
        const Eigen::Matrix2d S = P_.topLeftCorner<2, 2>() + R.cast<double>();
        const Eigen::Matrix<double, 4, 2> K = P_.leftCols<2>() * S.inverse();
        const Eigen::Vector2d innovation = z - x_.head<2>();
        x_ += K * innovation;
        P_ -= K * S * K.transpose();
        P_ = 0.5 * (P_ + P_.transpose()).eval();
    }
    started_ = true;
    t_state_ = t;
    t_here_ = std::max(t, t_here_);
    t_look_ = std::max(t, t_look_);
    here_ = 1.;
}

void PersonTrack::elapse(double t)
{
    if (not started_ or not std::isfinite(t) or t <= t_here_) return;
    here_ *= std::exp(-p_.leave_rate * (t - t_here_));
    t_here_ = t;
}

void PersonTrack::miss(double t, const View& view)
{
    if (not started_ or not std::isfinite(t) or t <= t_look_) return;
    elapse(t);
    const double dt = t - t_look_;
    t_look_ = t;

    // m: would the camera have shown the person? The predicted bearing, against the edges of the image.
    const Eigen::Vector2d d = state(t).head<2>().cast<double>() - view.camera.cast<double>();
    const Eigen::Vector2d across = Eigen::Vector2d(-d.y(), d.x()).normalized();
    const double sigma = std::sqrt(across.dot(covariance(t).topLeftCorner<2, 2>().cast<double>() * across)) / d.norm();
    const double off = std::remainder(std::atan2(d.y(), d.x()) - view.heading, 2. * std::numbers::pi);
    const auto below = [&](double edge) { return 0.5 * std::erfc(-(edge - off) / (sigma * std::numbers::sqrt2)); };
    double m = below(view.half_fov) - below(-view.half_fov);
    if (not std::isfinite(m)) m = 0.;               // the camera is on the person: a miss there says nothing

    // Two hypotheses, still here or gone. Misses are correlated: one independent look per dropout time.
    const double unseen = std::pow(1. - p_.p_detect * m, dt / p_.dropout_s);
    here_ = here_ * unseen / (here_ * unseen + 1. - here_);
}

Eigen::Vector4f PersonTrack::state(double t) const { return (step(t - t_state_).F * x_).cast<float>(); }

Eigen::Matrix4f PersonTrack::covariance(double t) const
{
    const auto [F, Q] = step(t - t_state_);
    return (F * P_ * F.transpose() + Q).cast<float>();
}
}
