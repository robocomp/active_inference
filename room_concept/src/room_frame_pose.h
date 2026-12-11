#pragma once
// The robot's pose in the frame of the room its RT edge hangs from, plus that room's name. Header-only so the
// gt_error.csv columns room_name,room_est_x,room_est_y,room_est_yaw can be tested without a graph.
#include <Eigen/Geometry>
#include <cmath>
#include <ostream>
#include <string>

namespace rc
{
struct RoomFramePose { std::string name; float x = NAN, y = NAN, yaw = NAN; };

/// `room_T_robot` is room <- robot in the room's own frame.
inline RoomFramePose make_room_frame_pose(std::string name, const Eigen::Affine2f& room_T_robot)
{
    return {std::move(name), room_T_robot.translation().x(), room_T_robot.translation().y(),
            std::atan2(room_T_robot.linear()(1, 0), room_T_robot.linear()(0, 0))};
}

/// Appends ",room_name,x,y,yaw\n" (the tail of a gt_error.csv row).
inline void write_room_pose_columns(std::ostream& o, const RoomFramePose& p)
{
    o << ',' << p.name << ',' << p.x << ',' << p.y << ',' << p.yaw << '\n';
}
}   // namespace rc
