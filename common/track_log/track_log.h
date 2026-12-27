/*
 * track_log.h — the per-update TRACK LOG of the object concept agents (countable_concept, hood_concept, cabinet_concept).
 *
 * WHY (2026-12-14). The agents wrote no per-update estimate of their objects: a viewpoint-vs-error analysis had only the 1–5 LTOM
 * keyframes per object. This is one CSV per agent per run, ONE ROW PER BELIEF-UPDATE CYCLE per owned instance: where the agent
 * believed the object was (room frame), how sure it was, how much evidence went in, and from where the robot looked.
 *
 * ONE writer, three callers. The agents' instance types differ, so each builds a Row from its own fields (a handful of lines at
 * the single publish site); the file format, the locale pinning, the rotation and the flush policy live here once.
 *
 * Rules kept (CLAUDE.md):
 *  - Locale: the stream is imbued with the classic locale and rows are formatted with std::format (locale-independent), so a
 *    comma decimal separator can never reach the file under LANG=es_ES.UTF-8. The Python reader uses plain float().
 *  - No DDS reader thread: append() is called from the agent's compute() (the main thread) only. It is NOT thread-safe by design.
 *  - Cost: one std::format + one write + flush per row (a few µs); an agent publishes ~10 rows/s per object.
 *  - Never fatal: a path that cannot be opened disables the log (one line on stdout), the agent carries on.
 *  - Previous runs are kept beside the file (rc::diag::open_rotating), so a restart does not erase the run being analysed.
 *
 * Header-only, no DSR, no Qt.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <locale>
#include <print>
#include <string>
#include <string_view>

#include <Eigen/Core>

#include "../diag_log/rotating_csv.h"

namespace rc::tracklog
{

// The robot's pose in the ROOM frame. The agents read the camera (zed) pose, which is the cheap one they already have each
// cycle, and derive the body centre from it as read_odometry_and_pose does (zed +y is the forward axis, the mount has no
// rotation, ROBOT_GEOMETRY.md; the zed sits 0.075 m behind the body centre along its own +y).
struct RobotPose
{
    bool  ok  = false;
    float x   = 0.0f, y = 0.0f;
    float yaw = 0.0f;    // CCW, rad, of the forward (+y) axis: R(yaw)·(0,1) = (−sin yaw, cos yaw)
};

inline constexpr float kZedMountY = -0.075f;   // body centre → zed along the body's +y (the same constant the fitters use)

// room_T_zed (camera→room, 4×4) → the robot's pose in the room.
template <class Mat4>
RobotPose robot_pose_from_zed(const Mat4& M)
{
    const float zx = static_cast<float>(M(0, 3)), zy = static_cast<float>(M(1, 3));
    const float fx = static_cast<float>(M(0, 1)), fy = static_cast<float>(M(1, 1));
    RobotPose p;
    p.yaw = std::atan2(-fx, fy);
    // body centre = zed − R(yaw)·(0, kZedMountY),  R(yaw)·(0, m) = (−m sin yaw, m cos yaw)
    p.x = zx + kZedMountY * std::sin(p.yaw);
    p.y = zy - kZedMountY * std::cos(p.yaw);
    p.ok = std::isfinite(p.x) and std::isfinite(p.y) and std::isfinite(p.yaw);
    return p;
}

// One row. Extents: w along the object's x, d along its y (the "h" of the 6-state boxes), h the vertical extent. cz is the box
// centre height above the floor. NaN = not available (the writer prints "nan"; pandas reads it as NaN).
struct Row
{
    std::int64_t  wall_ms    = 0;     // system_clock epoch ms when the row was written
    std::uint64_t capture_ms = 0;     // capture stamp of the mask frame this update used (0: an aging cycle, no new capture)
    std::string   agent;              // [Agent] name
    std::string   node;               // DSR node name of the instance
    std::uint64_t node_id = 0;        // DSR node id
    std::string   cls;                // concept class
    std::uint64_t room_id = 0;        // DSR id of the room node the pose is expressed in
    float cx = NAN, cy = NAN, cz = NAN, yaw = NAN;     // centre (m) and yaw (rad), ROOM frame
    float w = NAN, d = NAN, h = NAN;                   // extents (m)
    float sd_x = NAN, sd_y = NAN, sd_yaw = NAN;        // posterior std (m, m, rad); yaw is the marginal one where the belief has it
    float sd_w = NAN, sd_d = NAN, sd_h = NAN;          // extent stds (m)
    float exist_L = NAN, exist_p = NAN;                // existence log-odds and P(exists)
    int   measured = 0;               // 1: this cycle took a measurement; 0: the belief only aged
    int   mask_px = 0;                // mask pixels of the assigned slices (0 when not measured)
    int   cam_pts = 0;                // camera points of this update (on-surface + residual)
    int   lidar_pts = 0;              // LiDAR returns the update selected (the latest update's, as the agent's diagnostics hold it)
    RobotPose robot;                  // robot pose in the room frame, this cycle (the current pose, ts=0)
    // GF2 (spec 2026-12-14 rev 1; countable only, NaN elsewhere): the learned measurement-noise scale λ̂ after this cycle, the update's
    // innovation chi-square d² and its DOF k, and the engine's three-way P(moved).
    float lambda_hat = NAN, innov_d2 = NAN, innov_k = NAN, p_moved = NAN;
    // ASK WHEN UNSURE, step 1 (spec 2026-12-27; common/ask/belief_history.h; countable only, NaN elsewhere): views so far, of them the
    // ones this object did not explain (a newborn merged back into it), and the sd of the estimate over the views.
    float n_views = NAN, n_unexplained = NAN, wander_w = NAN, wander_d = NAN, wander_h = NAN, wander_x = NAN, wander_y = NAN, wander_yaw = NAN;
};

inline constexpr std::string_view kHeader =
    "wall_ms,capture_ms,agent,node,node_id,class,room_id,cx,cy,cz,yaw,w,d,h,sd_x,sd_y,sd_yaw,sd_w,sd_d,sd_h,"
    "exist_L,exist_p,measured,mask_px,cam_pts,lidar_pts,robot_x,robot_y,robot_yaw,lambda_hat,innov_d2,innov_k,p_moved,"
    "n_views,n_unexplained,wander_w,wander_d,wander_h,wander_x,wander_y,wander_yaw\n";

// Sum of the mask pixels of the slices `idxs` of a packet (any packet with .slices[i].pixel_begin/.pixel_end).
template <class Packet, class Idxs>
int mask_pixels_of(const Packet& pkt, const Idxs& idxs)
{
    std::size_t n = 0;
    for (const int i : idxs)
        if (i >= 0 and static_cast<std::size_t>(i) < pkt.slices.size())
            n += pkt.slices[i].pixel_end - pkt.slices[i].pixel_begin;
    return static_cast<int>(n);
}

// One row as CSV text, newline included. Pure and locale-independent (std::format without 'L'). Names are written as-is: they
// are DSR node names / class names, which never contain a comma or a quote.
inline std::string format_row(const Row& r)
{
    return std::format("{},{},{},{},{},{},{},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},"
                       "{:.6g},{:.6g},{},{},{},{},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},"
                       "{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g}\n",
                       r.wall_ms, r.capture_ms, r.agent, r.node, r.node_id, r.cls, r.room_id,
                       r.cx, r.cy, r.cz, r.yaw, r.w, r.d, r.h, r.sd_x, r.sd_y, r.sd_yaw, r.sd_w, r.sd_d, r.sd_h,
                       r.exist_L, r.exist_p, r.measured, r.mask_px, r.cam_pts, r.lidar_pts,
                       r.robot.ok ? r.robot.x : float(NAN), r.robot.ok ? r.robot.y : float(NAN),
                       r.robot.ok ? r.robot.yaw : float(NAN), r.lambda_hat, r.innov_d2, r.innov_k, r.p_moved,
                       r.n_views, r.n_unexplained, r.wander_w, r.wander_d, r.wander_h, r.wander_x, r.wander_y, r.wander_yaw);
}

// The writer. Lazily opened on the first row; an empty path means the log is off.
class Writer
{
public:
    void configure(std::string path) { path_ = std::move(path); failed_ = false; }
    bool enabled() const { return not path_.empty() and not failed_; }
    const std::string& path() const { return path_; }

    void append(const Row& r)
    {
        if (not enabled()) return;
        if (not out_.is_open())
        {
            if (not rc::diag::open_rotating(out_, path_) or not out_.is_open())
            {
                std::print("[track_log] cannot open '{}' — the track log is off\n", path_);
                failed_ = true;
                return;
            }
            out_.imbue(std::locale::classic());
            out_ << kHeader;
            std::print("[track_log] writing {}\n", path_);
        }
        out_ << format_row(r);
        out_.flush();   // per row: the file is complete up to the last update even if the agent is killed
        if (not out_)
        {
            std::print("[track_log] write to '{}' failed — the track log is off\n", path_);
            failed_ = true;
        }
    }

private:
    std::string   path_;
    std::ofstream out_;
    bool          failed_ = false;
};

}   // namespace rc::tracklog
