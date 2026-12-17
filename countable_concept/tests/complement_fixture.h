// complement_fixture.h — a camera mask complement (src/countable_mask_complement.h) staged the way CountableFitter::build_complement
// stages it, for the replay tests (replay_test, tracker_replay_test): a pinhole camera standing in for the ZED's CameraAPI, the
// mask of a box's camera-facing faces rastered on a stride-2 grid, MaskMembership's signed distance, the room's walls and the
// frame's foreign boxes as occluders (floor off). The replay must rebuild this term from the dump alone.
#pragma once
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>
#include <Eigen/Core>
#include "countable_mask_complement.h"
#include "countable_mask_membership.h"
#include "countable_image_projection.h"
#include "ai_belief/beam_room.h"

namespace rc::test
{
// The camera: at `cam` (room frame), looking along room +y with no tilt, so camera X = room x, Y (forward) = room y, Z = room z
// and zed_T_room is a pure translation. The intrinsics are a 1280x960 sensor delivered at 640x480 (sx = sy = 0.5), so the
// delivered-size scaling of project_to_zed is exercised; the centre is deliberately not W/2 (CameraAPI truncates it to an int).
struct ComplementRig
{
    Eigen::Vector3f cam = Eigen::Vector3f::Zero();
    int cols = 640, rows = 480;
    std::uint32_t width = 1280, height = 960;
    float focal_x = 800.0f, focal_y = 790.0f, centre_x = 641.0f, centre_y = 478.0f;
    Eigen::Matrix4f zed_T_room() const
    {
        Eigen::Matrix4f M = Eigen::Matrix4f::Identity();
        M.block<3, 1>(0, 3) = -cam;
        return M;
    }
};

// The stand-in for DSR::CameraAPI::project's pinhole branch (cortex api/dsr_camera_api.cpp), transcribed independently of the
// replay's copy: cx, cy are ints (the default arguments take centre_x/centre_y truncated).
inline Eigen::Vector2d rig_camera_project(const ComplementRig& r, const Eigen::Vector3d& p)
{
    const int cx = static_cast<int>(r.centre_x), cy = static_cast<int>(r.centre_y);
    Eigen::Vector2d proj;
    proj << r.focal_x * p.x() / p.y() + cx, -r.focal_y * p.z() / p.y() + cy;
    return proj;
}

// CountableProjection::project_to_zed with the rig as the camera (the agent's call: the shared arithmetic over CameraAPI::project).
inline std::optional<Eigen::Vector3f> rig_project(const ComplementRig& r, const Eigen::Matrix4f& zed_T_room, const Eigen::Vector3f& p_room)
{
    return rc::image::project_room_to_frame(zed_T_room, p_room, r.cols, r.rows, r.width, r.height,
                                            [&r](const Eigen::Vector3d& p) { return rig_camera_project(r, p); });
}

// CountableProjection::intrinsics with the rig as the camera (the principal point read back from the projection at the axis).
inline rc::image::CameraIntrinsics rig_intrinsics(const ComplementRig& r)
{
    rc::image::CameraIntrinsics k;
    k.width = r.width; k.height = r.height; k.focal_x = r.focal_x; k.focal_y = r.focal_y; k.model = rc::image::kModelPinhole;
    const Eigen::Vector2d c = rig_camera_project(r, Eigen::Vector3d(0.0, 1.0, 0.0));
    k.centre_x = static_cast<float>(c.x());
    k.centre_y = static_cast<float>(c.y());
    return k;
}

// The mask: the pixels of the floor-standing box's front face (y = c.y − d/2) and top face (z = H), on a stride-2 raster.
inline std::vector<Eigen::Vector2f> rig_box_mask(const ComplementRig& r, const Eigen::Vector2f& c, float w, float d, float H)
{
    const Eigen::Matrix4f T = r.zed_T_room();
    std::set<std::pair<int, int>> px;
    constexpr int n = 160;
    for (int i = 0; i <= n; ++i)
        for (int j = 0; j <= n; ++j)
        {
            const float u = float(i) / n - 0.5f, v = float(j) / n;
            for (const Eigen::Vector3f& p : {Eigen::Vector3f(c.x() + u * w, c.y() - 0.5f * d, v * H),
                                             Eigen::Vector3f(c.x() + u * w, c.y() + (v - 0.5f) * d, H)})
                if (const auto q = rig_project(r, T, p))
                    px.emplace(2 * int(std::lround(q->x() / 2.0f)), 2 * int(std::lround(q->y() / 2.0f)));
        }
    std::vector<Eigen::Vector2f> out;
    out.reserve(px.size());
    for (const auto& [col, row] : px) out.emplace_back(float(col), float(row));
    return out;
}

// The complement as build_complement stages it (the fitter's scalars at their test values); nullopt when it would be (no mask).
inline std::optional<rc::complement::MaskComplement> rig_complement(const ComplementRig& r, const std::vector<Eigen::Vector2f>& pixels,
                                                                    std::size_t n_points, std::vector<rc::ai::beam::RoomWall> walls,
                                                                    const std::vector<rc::ai::beam::ForeignBox>& neighbours)
{
    if (pixels.empty() or n_points == 0) return std::nullopt;
    auto mm = rc::MaskMembership::build(std::span<const Eigen::Vector2f>(pixels));
    if (mm.empty()) return std::nullopt;
    rc::complement::MaskComplement mc;
    mc.origin = r.cam;
    const Eigen::Matrix4f T = r.zed_T_room();
    mc.project = [r, T](const Eigen::Vector3f& p) { return rig_project(r, T, p); };
    const float q = mm.stride_px();
    mc.signed_px = [mm = std::move(mm)](float c, float rr) { return mm.signed_distance_px(c, rr); };
    mc.f_px = 0.5f * (r.focal_x * static_cast<float>(r.cols) / static_cast<float>(r.width)
                      + r.focal_y * static_cast<float>(r.rows) / static_cast<float>(r.height));
    mc.stride_px = q;
    mc.sigma_range_m = 0.03f;
    mc.sigma_chain_m = 0.01f;
    mc.mot_pos_var_m2 = 1.0e-5f;
    mc.eps = 0.085;
    mc.px_per_point = static_cast<double>(pixels.size()) * static_cast<double>(q) * static_cast<double>(q) / static_cast<double>(n_points);
    mc.occluders.floor = false;
    mc.occluders.walls = std::move(walls);
    mc.occluders.neighbours = neighbours;
    mc.source.zed_T_room = T;   // the recorded inputs (build_complement, Task 1b)
    mc.source.cols = r.cols;
    mc.source.rows = r.rows;
    mc.source.camera = rig_intrinsics(r);
    mc.source.mask_pixels = pixels;
    for (const auto& q : rc::image::kProbePoints)   // the probe guard, as build_complement samples CameraAPI::project
    {
        const Eigen::Vector3d pc(q[0], q[1], q[2]);
        mc.source.probe_cam.push_back(pc);
        mc.source.probe_uv.push_back(rig_camera_project(r, pc));
    }
    if (not mc.ok()) return std::nullopt;
    return mc;
}
}   // namespace rc::test
