// fit_frame_depth — MEASURE the leaf-depth channel's step statistic (door_frame_evidence.h frame_depth_steps) on recorded ZED
// depth frames with ground-truth camera poses, at KNOWN real doorways and at placements on the walls of the same apartment.
// Writes one CSV row per measured edge sample; tools/fit_frame_depth.py fits the channel's densities from it.
//
// Data: retina/etc/zed_orbits (Webots ZED, 1280x720 RGB + Z16 depth in mm, poses.csv with cam_x/y/z/yaw; forward = (cos yaw,
// sin yaw), fx = fy = 448, principal point at the centre — robot_concept/shadow.json), and the apartment's geometry in
// tools/data/piso_orbits_world.txt (walls = the free-floor polygon, the two doorways, the furniture footprints).
// Classes:
//   door       an aperture at a real doorway (both stand SHUT in that world);
//   wall       a door-sized aperture slid along a wall with no doorway and no furniture footprint within kNearM of it;
//   furniture  the same with a furniture footprint within kNearM (Fridge excluded: it is the look-alike under study).
// Visibility: a sample is visible when the sightline crosses no other wall edge (walls included, hard, as the live
// wall_pass_weight at a promoted room's small σ); the probe's own frustum test does the rest. The leaf is shut, so no own-leaf
// weight. Reads are the live channel's: casing 0.06 m + registration 0.10 m windows (DoorConcept.FrameCasingM,
// Existence.BoundarySigmaM).
//
// Build + run (from door_concept/):
//   g++ -std=c++23 -O2 -I/usr/include/eigen3 -I/usr/include/opencv4 tools/fit_frame_depth.cpp -o /tmp/fit_frame_depth \
//       -lopencv_core -lopencv_imgproc -lopencv_imgcodecs
//   /tmp/fit_frame_depth ../retina/etc/zed_orbits tools/data/piso_orbits_world.txt > /tmp/frame_depth_samples.csv
#include <algorithm>
#include <charconv>
#include <format>
#include <limits>
#include <clocale>
#include <cmath>
#include <fstream>
#include <print>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "../src/door_frame_evidence.cpp"
#include "../../common/contour_edge/contour_edge_check.cpp"
#include "../../common/contour_edge/contour_edge_project.cpp"
#include "../../common/contour_edge/contour_depth_check.cpp"

using rc::door::Aperture;

namespace
{
constexpr float kNearM = 0.6f;       // a footprint this close to the placed opening stands in front of it (classification of the DATA, not of the model)
constexpr float kStepM = 0.5f;       // placement spacing along a wall (sampling resolution)
constexpr float kDoorW = 1.0f, kDoorH = 2.1f;

struct Door { std::string name; Eigen::Vector2f a, b; float s0, s1, top; };
struct Box { std::string name; float x0, x1, y0, y1; };
struct Pose { std::string stamp; float x, y, z, yaw; };

float num(std::string_view t)
{
    float v = std::numeric_limits<float>::quiet_NaN();
    std::from_chars(t.data(), t.data() + t.size(), v);
    return v;
}

std::vector<std::string> split(const std::string& line, char sep)
{
    std::vector<std::string> out;
    std::string cur;
    std::istringstream is(line);
    while (std::getline(is, cur, sep)) if (not cur.empty() or sep == ',') out.push_back(cur);
    return out;
}

bool segments_cross(const Eigen::Vector2f& p, const Eigen::Vector2f& q, const Eigen::Vector2f& a, const Eigen::Vector2f& b)
{
    const auto cr = [](const Eigen::Vector2f& u, const Eigen::Vector2f& v) { return u.x() * v.y() - u.y() * v.x(); };
    const Eigen::Vector2f r = q - p, s = b - a;
    const float den = cr(r, s);
    if (std::abs(den) < 1e-9f) return false;
    const float t = cr(a - p, s) / den, u = cr(a - p, r) / den;
    return t > 1e-4f and t < 1.0f - 1e-4f and u >= 0.0f and u <= 1.0f;
}

float box_segment_distance(const Box& bx, const Eigen::Vector2f& a, const Eigen::Vector2f& b)
{
    float best = std::numeric_limits<float>::infinity();
    for (int i = 0; i <= 20; ++i)
    {
        const Eigen::Vector2f p = a + (b - a) * (static_cast<float>(i) / 20.0f);
        const float dx = std::max({bx.x0 - p.x(), 0.0f, p.x() - bx.x1}), dy = std::max({bx.y0 - p.y(), 0.0f, p.y() - bx.y1});
        best = std::min(best, std::hypot(dx, dy));
    }
    return best;
}
}  // namespace

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");   // the agents run under Qt's setlocale: parse exactly as they would (CLAUDE.md)
    if (argc < 3) { std::println(stderr, "usage: fit_frame_depth <zed_orbits dir> <world.txt> [frame stride]"); return 2; }
    const std::string dir = std::string(argv[1]) + "/";
    const int stride = argc > 3 ? std::max(1, static_cast<int>(num(argv[3]))) : 1;
    std::vector<Eigen::Vector2f> loop;
    std::vector<Door> doors;
    std::vector<Box> boxes;
    {
        std::ifstream f(argv[2]);
        std::string line;
        while (std::getline(f, line))
        {
            if (line.empty() or line[0] == '#') continue;
            const auto c = split(line, ' ');
            if (c[0] == "loop" and c.size() >= 3) loop.emplace_back(num(c[1]), num(c[2]));
            else if (c[0] == "door" and c.size() >= 9)
                doors.push_back({c[1], {num(c[2]), num(c[3])}, {num(c[4]), num(c[5])}, num(c[6]), num(c[7]), num(c[8])});
            else if (c[0] == "furniture" and c.size() >= 6) boxes.push_back({c[1], num(c[2]), num(c[3]), num(c[4]), num(c[5])});
        }
    }
    // Every aperture to score: the doorways, and door-sized placements along every wall edge.
    struct Placement { Aperture ap; std::string cls, label; std::size_t edge; };
    std::vector<Placement> places;
    const auto edge_of = [&](const Eigen::Vector2f& a, const Eigen::Vector2f& b) -> std::size_t
    {
        std::size_t best = 0; float bd = std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < loop.size(); ++i)
        {
            const float d = (loop[i] - a).norm() + (loop[(i + 1) % loop.size()] - b).norm();
            const float d2 = (loop[i] - b).norm() + (loop[(i + 1) % loop.size()] - a).norm();
            if (std::min(d, d2) < bd) { bd = std::min(d, d2); best = i; }
        }
        return best;
    };
    for (const auto& d : doors)
    {
        Aperture ap; ap.wall_O = d.a; ap.wall_u = (d.b - d.a).normalized(); ap.s = d.s0; ap.w = d.s1 - d.s0; ap.h = d.top;
        ap.floor_z = 0.0f; ap.thickness = 0.05f;
        places.push_back({ap, "door", d.name, edge_of(d.a, d.b)});
    }
    for (std::size_t i = 0; i < loop.size(); ++i)
    {
        const Eigen::Vector2f a = loop[i], b = loop[(i + 1) % loop.size()];
        const float L = (b - a).norm();
        const Eigen::Vector2f u = (b - a) / L;
        for (float s = 0.15f; s + kDoorW + 0.15f <= L; s += kStepM)
        {
            const Eigen::Vector2f p0 = a + s * u, p1 = a + (s + kDoorW) * u;
            bool near_door = false;
            for (const auto& d : doors)
                if (edge_of(d.a, d.b) == i)
                {
                    const Eigen::Vector2f du = (d.b - d.a).normalized();
                    const float q0 = (p0 - d.a).dot(du), q1 = (p1 - d.a).dot(du);
                    if (std::max(q0, q1) > d.s0 - kNearM and std::min(q0, q1) < d.s1 + kNearM) near_door = true;
                }
            if (near_door) continue;
            std::string cls = "wall", label = std::format("edge{}_s{:.2f}", i, s);
            bool fridge = false;
            for (const auto& bx : boxes)
                if (box_segment_distance(bx, p0, p1) < kNearM)
                {
                    if (bx.name == "Fridge") fridge = true;
                    cls = "furniture"; label += "_" + bx.name;
                }
            if (fridge) continue;   // the look-alike under study is not measured
            Aperture ap; ap.wall_O = a; ap.wall_u = u; ap.s = s; ap.w = kDoorW; ap.h = kDoorH; ap.floor_z = 0.0f; ap.thickness = 0.05f;
            places.push_back({ap, cls, label, i});
        }
    }
    std::vector<Pose> poses;
    {
        std::ifstream f(dir + "poses.csv");
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line))
        {
            const auto c = split(line, ',');
            if (c.size() < 6) continue;
            poses.push_back({c[0], num(c[2]), num(c[3]), num(c[4]), num(c[5])});
        }
    }
    rc::edges::ContourDepthParams dp;   // the live reads (offsets 3-6 px; σ_step unused here)
    std::println("class,label,stamp,range_m,vis_frac,x,w");
    for (std::size_t k = 0; k < poses.size(); k += static_cast<std::size_t>(stride))
    {
        const Pose& c = poses[k];
        const cv::Mat z16 = cv::imread(dir + c.stamp + "_depth.png", cv::IMREAD_UNCHANGED);
        if (z16.empty() or z16.type() != CV_16U) continue;
        cv::Mat depth(z16.size(), CV_32F);
        for (int r = 0; r < z16.rows; ++r)
            for (int q = 0; q < z16.cols; ++q)
            {
                const auto v = z16.at<std::uint16_t>(r, q);
                depth.at<float>(r, q) = v == 0 ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(v) / 1000.0f;
            }
        const float cy = std::cos(c.yaw), sy = std::sin(c.yaw);
        const rc::edges::PointProjector project = [&](const Eigen::Vector3d& P) -> std::optional<rc::edges::ProjectedVertex>
        {
            const double dx = P.x() - c.x, dy = P.y() - c.y, dz = P.z() - c.z;
            const double F = dx * cy + dy * sy, X = dx * sy - dy * cy;
            if (F <= 0.20) return std::nullopt;
            rc::edges::ProjectedVertex v;
            v.px = cv::Point2f(static_cast<float>(640.0 + 448.0 * X / F), static_cast<float>(360.0 - 448.0 * dz / F));
            v.depth_m = static_cast<float>(F);
            return v;
        };
        const Eigen::Vector2f cam(c.x, c.y);
        for (const auto& pl : places)
        {
            const float range = (pl.ap.centre_xy() - cam).norm();
            // the camera must stand on the room side of the wall the opening is cut in
            const Eigen::Vector2f n(-pl.ap.wall_u.y(), pl.ap.wall_u.x());
            const Eigen::Vector2f a = loop[pl.edge];
            const float side = (cam - a).dot(n);
            const Eigen::Vector2f probe_in = pl.ap.centre_xy() + 0.3f * n * (side > 0 ? 1.0f : -1.0f);
            {   // inside the apartment on that side? (point-in-polygon of a point just off the wall toward the camera)
                bool in = false;
                for (std::size_t i = 0, j = loop.size() - 1; i < loop.size(); j = i++)
                    if ((loop[i].y() > probe_in.y()) != (loop[j].y() > probe_in.y())
                        and probe_in.x() < (loop[j].x() - loop[i].x()) * (probe_in.y() - loop[i].y()) / (loop[j].y() - loop[i].y()) + loop[i].x())
                        in = not in;
                if (not in) continue;
            }
            const rc::door::PointVisibility visible = [&](const Eigen::Vector3f& P) -> float
            {
                const Eigen::Vector2f p(P.x(), P.y());
                for (std::size_t i = 0; i < loop.size(); ++i)
                    if (i != pl.edge and segments_cross(cam, p, loop[i], loop[(i + 1) % loop.size()])) return 0.0f;
                return 1.0f;
            };
            const auto probe = rc::door::build_frame_probe(pl.ap, project, visible, nullptr, 1280, 720, 0.06f, 0.10f, 0.0f);
            if (probe.samples.empty()) continue;
            for (const auto& st : rc::door::frame_depth_steps(probe, depth, dp))
                std::println("{},{},{},{:.3f},{:.3f},{:.4f},{:.3f}", pl.cls, pl.label, c.stamp, range, probe.vis_frac(), st.x, st.w);
        }
    }
    return 0;
}
