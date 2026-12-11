// gt_error.csv room columns: a row written from a known state carries a non-empty room_name and the exact pose.
#include "room_frame_pose.h"
#include <cstdio>
#include <sstream>

int main()
{
    int fails = 0;
    const auto check = [&](bool ok, const char* what) { if (not ok) { std::printf("FAIL: %s\n", what); ++fails; } };

    Eigen::Affine2f T = Eigen::Affine2f::Identity();
    T.linear() = Eigen::Rotation2Df(0.5f).toRotationMatrix();
    T.translation() = Eigen::Vector2f(1.25f, -2.5f);
    const auto p = rc::make_room_frame_pose("room_2", T);
    check(p.name == "room_2", "name carried");
    check(std::abs(p.x - 1.25f) < 1e-6f and std::abs(p.y + 2.5f) < 1e-6f, "xy matches");
    check(std::abs(p.yaw - 0.5f) < 1e-6f, "yaw matches");

    std::ostringstream o;
    rc::write_room_pose_columns(o, p);
    check(o.str() == ",room_2,1.25,-2.5,0.5\n", "row tail text");
    std::ostringstream e;
    rc::write_room_pose_columns(e, rc::RoomFramePose{});
    check(e.str() == ",,nan,nan,nan\n", "unset pose is empty name + nan (still 4 columns)");

    std::printf(fails == 0 ? "room_frame_pose_test: PASS\n" : "room_frame_pose_test: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
