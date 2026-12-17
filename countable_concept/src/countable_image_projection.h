// countable_image_projection.h — room point → delivered-image pixel, the arithmetic CountableProjection::project_to_zed runs, as a
// PURE function (no DSR, no OpenCV) so the replay rebuilds the camera mask complement's projection with the SAME code the agent
// runs (object replay bench, Task 1b). The camera's own projection enters as a callable: live it is DSR::CameraAPI::project; on
// replay it is pinhole_project below, fed the intrinsics the dump recorded.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>   // .homogeneous()

namespace rc::image
{

// DSR::CameraAPI::ProjectionModel's values (static_assert'ed against the enum in countable_projection.cpp); −1 = not recorded.
inline constexpr std::int32_t kModelUnknown = -1, kModelPinhole = 0, kModelEquirectangular = 1, kModelCylindrical = 2;

// The camera as DSR::CameraAPI holds it: the sensor size, the focal lengths and the principal point (px), and the model. The
// principal point is the one project() USES — its default arguments truncate centre_x/centre_y to an int — read back from
// CameraAPI::project at the optical axis (CountableProjection::intrinsics), so it is integral.
struct CameraIntrinsics
{
    std::uint32_t width = 0, height = 0;
    float focal_x = 0.0f, focal_y = 0.0f, centre_x = 0.0f, centre_y = 0.0f;
    std::int32_t model = kModelUnknown;
};

// DSR::CameraAPI::project's PINHOLE branch (cortex api/dsr_camera_api.cpp), copied — the replay has no DSR graph to build a
// CameraAPI from. Same operand types and order: float focal × double coordinate, the int principal point promoted to double.
inline Eigen::Vector2d pinhole_project(const CameraIntrinsics& k, const Eigen::Vector3d& p)
{
    const int cx = static_cast<int>(k.centre_x), cy = static_cast<int>(k.centre_y);
    Eigen::Vector2d proj;
    proj << k.focal_x * p.x() / p.y() + cx, -k.focal_y * p.z() / p.y() + cy;   // Y forward, Z up; rows grow downwards
    return proj;
}

// The PROBE GUARD on that copy: camera-frame points (X right, Y forward, Z up) at which the agent samples the live
// CameraAPI::project and records input and output with the complement (ComplementSource::probe_*); the replay re-projects them
// with pinhole_project and requires the same bits (rc::replay::complement_probe_mismatches). A drift of libdsr from the copy then
// shows on the first real tape instead of as an unexplained dth_live. Near the axis, off-centre low right, off-centre high left;
// mantissas deliberately not round.
inline constexpr std::array<std::array<double, 3>, 3> kProbePoints{{{0.0137, 2.0, -0.0291}, {0.4113, 1.7, -0.3301}, {-0.7219, 2.9, 0.5167}}};

// project_to_zed's body: the camera frame's 0.20 m near clip, the camera's projection at sensor size, the scale to the DELIVERED
// image (frame_cols × frame_rows) and its bounds. (col, row, depth = the camera-frame forward coordinate); nullopt off the image.
template <class CameraProject>
std::optional<Eigen::Vector3f> project_room_to_frame(const Eigen::Matrix4f& zed_T_room, const Eigen::Vector3f& p_room, int frame_cols,
                                                     int frame_rows, std::uint32_t cam_width, std::uint32_t cam_height,
                                                     CameraProject&& camera_project)
{
    if (frame_cols <= 0 or frame_rows <= 0)
        return std::nullopt;
    const float W = static_cast<float>(cam_width);
    const float H = static_cast<float>(cam_height);
    if (W <= 0.f or H <= 0.f)
        return std::nullopt;
    const float sx = static_cast<float>(frame_cols) / W, sy = static_cast<float>(frame_rows) / H;
    const Eigen::Vector4f Pc = zed_T_room * p_room.homogeneous();
    if (Pc.y() < 0.20f)                                              // behind / at the image plane (near clip)
        return std::nullopt;
    const Eigen::Vector2d uv = camera_project(Eigen::Vector3d(Pc.x(), Pc.y(), Pc.z()));
    if (not std::isfinite(uv.x()) or not std::isfinite(uv.y()))
        return std::nullopt;
    const float col = static_cast<float>(uv.x()) * sx, row = static_cast<float>(uv.y()) * sy;
    if (col < 0.f or col >= static_cast<float>(frame_cols) or row < 0.f or row >= static_cast<float>(frame_rows))
        return std::nullopt;
    return Eigen::Vector3f(col, row, Pc.y());   // depth = camera-frame forward coordinate (y), as the depth plane stores it
}

}   // namespace rc::image
