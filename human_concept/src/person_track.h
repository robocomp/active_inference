#pragma once
#include <Eigen/Dense>

namespace rc::human
{
/// How people move and how the detector fails. Physical quantities, not switches.
struct TrackParams
{
    float speed_sigma    = 0.8f;   // m/s, walking speed of a person: stationary spread of the velocity
    float speed_memory_s = 1.5f;   // s, how long a walking velocity persists
    float leave_rate     = 0.05f;  // 1/s, chance per second that an unseen person went out of reach of the camera
    float dropout_s      = 2.0f;   // s, persistence of detector dropouts (1.9 s seen in avatar run-01, person in view)
    float p_detect       = 0.9f;   // detection of a person fully in view
};

/// Where the camera was and where it looked. Room frame; `heading` is the FORWARD heading.
struct View
{
    Eigen::Vector2f camera;
    float heading;                 // rad
    float half_fov;                // rad
};

/**
 * Where a person is, seen or not: position and velocity on the floor, and the probability that the person can still be
 * found by looking.
 *
 * The velocity is an Ornstein-Uhlenbeck process, so an unseen walk goes on for about speed_memory_s and then stops being
 * known, while the covariance keeps growing. Not seeing the person only counts against "still here" as far as the camera
 * would have shown them; looking elsewhere says almost nothing.
 *
 * Times in seconds, on any one clock. Eigen only: no DSR.
 */
class PersonTrack
{
public:
    explicit PersonTrack(TrackParams p = {}) : p_(p) {}

    void observe(double t, const Eigen::Vector2f& xy, const Eigen::Matrix2f& R);
    void miss(double t, const View& view);          // a fresh camera frame without this person
    void elapse(double t);                          // time passes, seen or not: an unseen person may leave

    [[nodiscard]] bool started() const { return started_; }
    [[nodiscard]] Eigen::Vector4f state(double t) const;          // x, y, vx, vy predicted to t
    [[nodiscard]] Eigen::Matrix4f covariance(double t) const;
    [[nodiscard]] float here() const { return static_cast<float>(here_); }

private:
    struct Step { Eigen::Matrix4d F, Q; };
    [[nodiscard]] Step step(double dt) const;

    TrackParams p_;
    bool started_ = false;
    double t_state_ = 0., here_ = 0.;
    double t_here_ = 0.;       // up to when the chance of leaving has been counted
    double t_look_ = 0.;       // the last camera frame counted, with or without the person
    Eigen::Vector4d x_ = Eigen::Vector4d::Zero();       // at t_state_, the last observation
    Eigen::Matrix4d P_ = Eigen::Matrix4d::Zero();
};
}
