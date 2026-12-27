// Track log writer (common/track_log/track_log.h): header and row have the same columns, numbers survive a comma-decimal locale,
// the robot pose is derived from the camera pose the way the fitters do, a restart keeps the previous run, and a bad path is not fatal.
#include "track_log/track_log.h"
#include <Eigen/Geometry>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

static int fails = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static std::vector<std::string> split(const std::string& s)
{
    std::vector<std::string> out; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) out.push_back(t);
    return out;
}

int main()
{
    std::setlocale(LC_ALL, "");   // the agents run under Qt, which does this; a harness without it would not see a locale bug
    try { std::locale::global(std::locale("es_ES.UTF-8")); } catch (...) {}   // if the box has it: the worst case for a writer

    rc::tracklog::Row r;
    r.wall_ms = 1785763853131LL; r.capture_ms = 1785763853000ULL; r.agent = "chair_concept"; r.node = "chair_3"; r.node_id = 77;
    r.cls = "chair"; r.room_id = 12; r.cx = 1.25f; r.cy = -2.5f; r.cz = 0.45f; r.yaw = 0.75f; r.w = 0.5f; r.d = 0.55f; r.h = 0.9f;
    r.sd_x = 0.02f; r.sd_y = 0.03f; r.sd_yaw = 0.1f; r.sd_w = 0.01f; r.sd_d = 0.012f; r.sd_h = 0.02f;
    r.exist_L = 2.5f; r.exist_p = 0.924f; r.measured = 1; r.mask_px = 4096; r.cam_pts = 311; r.lidar_pts = 42;
    r.robot = {true, 0.5f, 1.5f, -0.3f};
    r.n_views = 4.5f; r.n_unexplained = 1.5f; r.wander_w = 0.125f; r.wander_yaw = 0.25f;

    const std::string line = rc::tracklog::format_row(r);
    CHECK(line.back() == '\n');
    CHECK(line.find('"') == std::string::npos);
    const auto cols = split(line.substr(0, line.size() - 1));
    const auto head = split(std::string(rc::tracklog::kHeader.substr(0, rc::tracklog::kHeader.size() - 1)));
    CHECK(cols.size() == head.size() and head.size() == 41);   // 29 + GF2 lambda_hat, innov_d2, innov_k, p_moved + 8 of the belief's history
    CHECK(head[32] == "p_moved" and head[33] == "n_views" and head[34] == "n_unexplained" and head[35] == "wander_w" and head[40] == "wander_yaw");
    CHECK(cols[33] == "4.5" and cols[34] == "1.5" and cols[35] == "0.125" and cols[40] == "0.25");
    CHECK(cols[36] == "nan");                          // unknown is not zero
    CHECK(cols[0] == "1785763853131");                 // no thousands separators
    CHECK(cols[7] == "1.25" and cols[8] == "-2.5");    // points, not commas
    CHECK(std::atof(cols[11].c_str()) >= 0.0);         // parses
    CHECK(head[7] == "cx" and head[26] == "robot_x" and head[28] == "robot_yaw");

    // robot pose from a camera pose: robot at (2, 3) heading yaw = 0.8, zed 0.075 m behind the body centre
    {
        const float yaw = 0.8f, bx = 2.0f, by = 3.0f;
        Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
        const Eigen::Matrix2d R = Eigen::Rotation2Dd(yaw).toRotationMatrix();
        M.block<2, 2>(0, 0) = R;
        const Eigen::Vector2d zed = Eigen::Vector2d(bx, by) + R * Eigen::Vector2d(0.0, rc::tracklog::kZedMountY);
        M(0, 3) = zed.x(); M(1, 3) = zed.y();
        const auto p = rc::tracklog::robot_pose_from_zed(M);
        CHECK(p.ok and std::abs(p.x - bx) < 1e-5f and std::abs(p.y - by) < 1e-5f and std::abs(p.yaw - yaw) < 1e-5f);
    }

    // the writer: header once, one line per row, a restart keeps the previous run, a bad path is not fatal
    {
        const auto dir = std::filesystem::temp_directory_path() / "track_log_test_dir";
        std::filesystem::remove_all(dir); std::filesystem::create_directories(dir);
        const std::string path = (dir / "track_log.csv").string();
        {
            rc::tracklog::Writer w; w.configure(path);
            w.append(r); w.append(r); w.append(r);
        }
        std::ifstream f(path); std::string l; int n = 0; while (std::getline(f, l)) ++n;
        CHECK(n == 4);   // header + 3 rows
        {
            rc::tracklog::Writer w2; w2.configure(path); w2.append(r);
        }
        int kept = 0;
        for (const auto& e : std::filesystem::directory_iterator(dir)) if (e.path().filename().string().rfind("track_log.csv.", 0) == 0) ++kept;
        CHECK(kept == 1);
        rc::tracklog::Writer off; CHECK(not off.enabled());        // empty path = off
        off.append(r);                                              // no-op
        rc::tracklog::Writer bad; bad.configure("/nonexistent_dir_zz/x.csv"); bad.append(r); CHECK(not bad.enabled());
        std::filesystem::remove_all(dir);
    }
    if (fails == 0) std::puts("track_log_test OK");
    return fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
