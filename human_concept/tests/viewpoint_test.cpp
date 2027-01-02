// The viewpoint offered on the far side of a person must be a place inside the room where the robot fits. Run: bash test_viewpoint.sh
#include "epistemic_planner.h"

#include <print>

int main()
{
    rc::nbv::Sensor sensor;
    sensor.hfov_rad = 1.9f; sensor.vfov_rad = 1.2f; sensor.height_m = 1.2f;
    const rc::EpistemicPlanner planner;
    const std::vector<Eigen::Vector2f> room{{0.f, 0.f}, {10.f, 0.f}, {10.f, 6.f}, {0.f, 6.f}};
    const Eigen::Vector2f camera(1.f, 3.f);
    int failures = 0;
    const auto check = [&](bool ok, const char* what) { std::println("{} {}", ok ? "ok  " : "FAIL", what); failures += not ok; };

    check(sensor.complete(), "the camera model is complete");
    const auto middle = planner.compute({4.f, 3.f}, camera, 1.f, sensor, {}, room);
    check(middle.valid and middle.epistemic_target_x_m > 4.f and middle.epistemic_target_x_m < 10.f, "person in the middle: a viewpoint behind them, inside the room");
    check(not planner.compute({9.5f, 3.f}, camera, 1.f, sensor, {}, room).valid, "person by the wall: the viewpoint would be outside the room, none is offered");
    const float beyond = middle.epistemic_target_x_m - 4.f;
    check(not planner.compute({10.f - beyond - 0.1f, 3.f}, camera, 1.f, sensor, {}, room).valid, "viewpoint 10 cm from the wall: the robot does not fit, none is offered");
    check(planner.compute({9.5f, 3.f}, camera, 1.f, sensor).valid, "no room outline known: no restriction, as in the other planners");
    std::println("{}", failures == 0 ? "ALL OK" : "FAILED");
    return failures;
}
