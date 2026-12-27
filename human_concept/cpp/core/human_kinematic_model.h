// human_kinematic_model.h
// BODY_18 kinematic generator using fixed segment lengths + main joint angles only.
// Infers angles (not bone lengths) for shoulders, elbows, and articulated legs.
// Outputs canonical keypoints (18,3), pelvis/root near origin, Y-up.
//
// Ported from human_kinematic_model.py. Pure Eigen (float32), no torch/DSR.
#pragma once

#include <Eigen/Dense>
#include <array>
#include <optional>

#include "body18.h"

namespace rc::human
{
// Parameter vector layout (17 DOF), preserving the original first 11 entries:
//   [0..2] sh_L  (yaw, pitch, roll)
//   [3..5] sh_R  (yaw, pitch, roll)
//   [6]    el_L  (flex)
//   [7]    el_R  (flex)
//   [8]    lb_x  (lower-body translation x)
//   [9]    lb_z  (lower-body translation z)
//   [10]   lb_roll (lower-body rotation about Y)
// [11..13] left hip flexion, lateral angle, knee flexion. [14..16] right.
inline constexpr int DOF = 17;
inline constexpr int LEG_L = 11, LEG_R = 14;
inline const Eigen::Vector3f leg_min(-.8f,-1.25f,0.f), leg_max(2.6f,1.25f,2.85f);
using PoseVector = Eigen::Matrix<float, DOF, 1>;
using KpArray = Eigen::Matrix<float, NUM_KP, 3>;  // 18x3 keypoints



// Named accessors into the pose vector (mirrors _angles_from_vector).
struct Angles
{
    Eigen::Vector3f sh_L;   // yaw, pitch, roll
    Eigen::Vector3f sh_R;   // yaw, pitch, roll
    float el_L;
    float el_R;
    float lb_x;
    float lb_z;
    float lb_roll;
    Eigen::Vector3f leg_L = Eigen::Vector3f::Zero(), leg_R = Eigen::Vector3f::Zero();

    static Angles from_vector(const PoseVector &x)
    {
        Angles a;
        a.sh_L    = x.segment<3>(0);
        a.sh_R    = x.segment<3>(3);
        a.el_L    = x(6);
        a.el_R    = x(7);
        a.lb_x    = x(8);
        a.lb_z    = x(9);
        a.lb_roll = x(10);
        a.leg_L = x.segment<3>(LEG_L);
        a.leg_R = x.segment<3>(LEG_R);
        return a;
    }
};

// ---------------- rotations ----------------
Eigen::Matrix3f Rx(float a);
Eigen::Matrix3f Ry(float a);
Eigen::Matrix3f Rz(float a);
// yaw about Y, pitch about X, roll about Z  ->  Ry(yaw) * Rx(pitch) * Rz(roll)
Eigen::Matrix3f euler_yaw_pitch_roll(float yaw, float pitch, float roll);

// ---------------- segment lengths (fixed) ----------------
struct SegmentLengths
{
    float torso;
    float shoulder_offset_x;
    float hip_offset_x;
    float upper_arm;
    float lower_arm;
    float thigh;
    float calf;
    // Face offsets relative to NECK (kept fixed, not optimized)
    Eigen::Vector3f nose_off;
    Eigen::Vector3f reye_off;
    Eigen::Vector3f leye_off;
    Eigen::Vector3f rear_off;
    Eigen::Vector3f lear_off;
};

// Derive fixed segment lengths and face offsets from a template skeleton (18x3).
SegmentLengths lengths_from_standard(const KpArray &standard_kp);

// Canonical BODY_18 rest-pose template used to derive lengths (from main.py).
KpArray standard_template();

// ---------------- kinematic model ----------------
class HumanKinematicModel
{
public:
    explicit HumanKinematicModel(const SegmentLengths &lengths) : L_(lengths) {}
    HumanKinematicModel() : L_(lengths_from_standard(standard_template())) {}   // default = standard template

    // 17-DOF angles -> 18x3 canonical keypoints.
    KpArray forward(const Angles &angles) const;
    KpArray forward(const PoseVector &x) const { return forward(Angles::from_vector(x)); }

    const SegmentLengths &lengths() const { return L_; }
    void set_lengths(const SegmentLengths &l) { L_ = l; }   // for per-person online calibration

private:
    SegmentLengths L_;
};

// Online per-person bone-length calibration: EMA the scalar segment lengths in `L` toward the limb
// distances measured from observed keypoints `kp` (room frame), weight `alpha` on the new measurement.
// A segment is only updated when BOTH its endpoints are finite AND (if `conf` is given) above
// `min_conf` [0,100] — so a low-confidence keypoint doesn't corrupt the calibrated lengths. Face
// offsets are left untouched. Sanity-bounds each measurement to [5cm, 1.2m].
using CalibrationFlags = std::array<bool,7>;
void calibrate_lengths(SegmentLengths &L, const KpArray &kp,
                       const std::optional<std::array<float, NUM_KP>> &conf,
                       float min_conf, float alpha, CalibrationFlags& initialized);

// ---------------- joint limits ----------------
// Per-group [min, max] in radians (positions for lb_x/lb_z are in meters).
struct JointLimits
{
    Eigen::Vector3f sh_min, sh_max;   // shoulder yaw/pitch/roll
    float el_min, el_max;             // elbow flex
    float lb_x_min, lb_x_max;
    float lb_z_min, lb_z_max;
    float lb_roll_min, lb_roll_max;
};

JointLimits default_joint_limits_radians();

}  // namespace rc::human
