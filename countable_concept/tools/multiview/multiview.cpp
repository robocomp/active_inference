// multiview.cpp — synthetic multi-viewpoint mask experiment (docs/superpowers/specs/2026-12-21-multiview-mask-experiment-design.md).
// The UNMODIFIED CountableFitter (compiled from ../../src) is driven frame by frame as SpecificWorker does. Only what the fitter asks
// the outside world for is answered here from a synthetic room: the camera (CountableProjection, whose .cpp is not linked) and the
// three lookups that read the DSR graph (read_odometry_and_pose, pose_at_stamp, lidar_sensor_now; the linker takes these
// definitions, see tests/CMakeLists.txt). Modes: --check | --table | --run SHARD NSHARDS | --dump (one run with a replay tape).
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <clocale>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <Eigen/Dense>
#include <dsr/api/dsr_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#define private public   // the harness builds an instance and fills the pose members the graph would fill
#include "countable_fitter.h"
#undef private
#include "cylinder_belief.h"
#include "countable_replay.h"   // the dump writer's frame tap (MV_CYL)
#include "countable_existence.h"
#include "countable_config.h"
#include "countable_projection.h"
#include "countable_lidar_sensor_file.h"
#include <genericworker.h>
#include "test_scene.h"

namespace fs = std::filesystem;
using Eigen::Vector2f, Eigen::Vector3f;
constexpr int   kW = 1280, kH = 720;
constexpr float kF = 448.1f, kCamZ = 0.9775f, kZedY = -0.075f, kHelY = -0.155f, kHelZ = 1.1075f;
constexpr float kLidarSigma = 0.02f, kPosSd = 0.01f, kYawSd = 0.5f * float(M_PI) / 180.0f, kHalf = 4.0f;   // room 8 x 8 m
constexpr float kRange = 2.4f;

// ── the robot: body centre and the yaw of its forward (+y) axis ──
struct Pose { Vector2f xy{0, 0}; float yaw = 0.0f;
    Vector2f fwd() const { return {-std::sin(yaw), std::cos(yaw)}; }
    Vector2f right() const { return {std::cos(yaw), std::sin(yaw)}; }
    Vector2f at(float side, float adv) const { return xy + side * right() + adv * fwd(); }
    Vector3f cam() const { const auto p = at(0, kZedY); return {p.x(), p.y(), kCamZ}; }
    Vector3f helios() const { const auto p = at(0, kHelY); return {p.x(), p.y(), kHelZ}; }
    Vector3f to_body(const Vector3f& p) const { const Vector2f d = p.head<2>() - xy; return {d.dot(right()), d.dot(fwd()), p.z()}; }
    Vector3f to_room(const Vector3f& b) const { const auto q = at(b.x(), b.y()); return {q.x(), q.y(), b.z()}; }
    Eigen::Matrix4d room_T_zed() const
    {
        Eigen::Matrix4d M = Eigen::Matrix4d::Identity();
        M.block<2, 1>(0, 0) = right().cast<double>(); M.block<2, 1>(0, 1) = fwd().cast<double>();
        M.block<3, 1>(0, 3) = cam().cast<double>();
        return M;
    }
};
struct Outside   // what the fitter would read from the graph this cycle
{
    Pose believed; Eigen::Vector3f twist{0, 0, 0};   // side, advance, omega
    std::uint64_t stamp = 0; rc::LidarSensor lidar; long n_pose = 0, n_odo = 0, n_sensor = 0;
} out;

// ── the camera, in place of countable_projection.cpp ──
namespace rc {
std::optional<Eigen::Matrix4d> CountableProjection::room_T_zed_matrix(std::uint64_t) const { return out.believed.room_T_zed(); }
bool CountableProjection::ensure_camera() { return true; }
rc::image::CameraIntrinsics CountableProjection::intrinsics() const
{ return {kW, kH, kF, kF, kW / 2.0f, kH / 2.0f, rc::image::kModelPinhole}; }
Eigen::Vector2d CountableProjection::camera_project(const Eigen::Vector3d& p) const { return rc::image::pinhole_project(intrinsics(), p); }
float CountableProjection::focal_px(int c, int r) const { return 0.5f * (kF * float(c) / kW + kF * float(r) / kH); }
std::optional<Vector3f> CountableProjection::project_to_zed(const Eigen::Matrix4f& zTr, const Vector3f& p, int c, int r) const
{ return rc::image::project_room_to_frame(zTr, p, c, r, kW, kH, [this](const Eigen::Vector3d& q) { return camera_project(q); }); }
void CountableProjection::compute_projected_roi(CountableInstance& i) { i.roi_valid = false; }           // controller's lock-on only
SilhouetteExistence CountableProjection::compute_silhouette_existence(const CountableInstance&) { return {}; }   // existence: not run
std::optional<FrontCue> CountableProjection::detect_front(const CountableState&, const rc::countable::VerticalSpan&, const cv::Mat&,
                                                          std::uint64_t) { return std::nullopt; }          // off in the sofa config
rc::edges::ContourSet CountableProjection::compute_contour_set(const CountableInstance&, std::uint64_t, int, int) { return {}; }
std::optional<float> CountableProjection::best_view_distance(float, float, float, float, float) { return std::nullopt; }
bool CountableProjection::self_test() { return true; }

// ── the three graph lookups ──
void CountableFitter::read_odometry_and_pose(const std::optional<Eigen::Matrix4d>& M)
{
    ++out.n_odo;
    have_pose_now_ = M.has_value();
    robot_yaw_now_ = out.believed.yaw; zed_xy_now_ = out.believed.at(0, kZedY); robot_xy_now_ = out.believed.xy;
    if (const auto o = lidar_channel_.helios_origin(); o) { helios_now_ = *o; have_helios_ = true; }
    odo_side_ = out.twist.x(); odo_adv_ = out.twist.y(); odo_omega_ = out.twist.z(); odo_ts_ = out.stamp;
    if (helios_ring_gap_rad_ <= 0.0f)
    {
        auto e = out.lidar.ring_elev_rad; std::ranges::sort(e);
        for (std::size_t i = 1; i < e.size(); ++i) helios_ring_gap_rad_ = std::max(helios_ring_gap_rad_, float(e[i] - e[i - 1]));
        helios_sigma_logged_ = true;
    }
}
CountableFitter::PoseAtStamp CountableFitter::pose_at_stamp(std::uint64_t) const
{
    ++out.n_pose;
    PoseAtStamp p; p.ok = true; p.robot_xy = out.believed.xy;
    p.sigma.diagonal() << double(kPosSd) * kPosSd, double(kPosSd) * kPosSd, double(kYawSd) * kYawSd;
    return p;
}
std::optional<LidarSensor> CountableFitter::lidar_sensor_now() const { ++out.n_sensor; return out.lidar; }
}   // namespace rc

// ── the object: fractions of (w, d, H); front = −y, back = +y (the card's own convention) ──
struct Part { float x, y, w, h, z1; };
static const std::vector<Part> kSofa{{0, -0.1775f, 0.844f, 0.645f, 0.571f}, {0, 0.3225f, 1, 0.355f, 1}, {-0.461f, 0, 0.078f, 1, 0.8f},
                                     {0.461f, 0, 0.078f, 1, 0.8f}};
static const std::vector<Part> kSolid{{0, 0, 1, 1, 1}};
struct Obj { float w, d, H; Vector2f c; float yaw; bool sofa;
    std::vector<rc::test::SceneBox> nbx;   // S2 neighbours (real solids: they occlude and return LiDAR hits; never part of the sofa's mask or step-back)
    std::vector<rc::test::SceneCyl> cyl;   // MV_CYL: the object is these vertical cylinders (label 1) instead of boxes; w = d = 2r, H = the top
    const std::vector<Part>& parts() const { return sofa ? kSofa : kSolid; }
    std::vector<rc::test::SceneBox> boxes() const
    {
        std::vector<rc::test::SceneBox> b;
        if (not cyl.empty()) return b;
        for (const auto& p : parts())
        {
            const Vector2f l(p.x * w, p.y * d), r(std::cos(yaw) * l.x() - std::sin(yaw) * l.y(), std::sin(yaw) * l.x() + std::cos(yaw) * l.y());
            b.push_back({c + r, yaw, p.w * w, p.h * d, p.z1 * H});
        }
        return b;
    }
};
static std::vector<rc::test::SceneWall> walls()
{ return {{{-kHalf, -kHalf}, {kHalf, -kHalf}, 3}, {{kHalf, -kHalf}, {kHalf, kHalf}, 3}, {{kHalf, kHalf}, {-kHalf, kHalf}, 3}, {{-kHalf, kHalf}, {-kHalf, -kHalf}, 3}}; }
static std::uint64_t key(std::initializer_list<std::uint64_t> v)
{ std::uint64_t h = 1469598103934665603ull; for (auto x : v) { h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); h *= 1099511628211ull; } return h; }
static Obj draw_obj(int id, bool sofa, bool wall, bool fridge = false)
{
    std::mt19937_64 g(key({11, std::uint64_t(id)}));
    std::normal_distribution<float> n;
    const auto pos = [&](float m, float s) { float v; do v = m + s * n(g); while (v < 0.5f); return v; };
    Obj o; o.sofa = sofa;
    if (fridge) { o.w = pos(0.60f, 0.08f); o.d = pos(0.60f, 0.08f); o.H = pos(1.90f, 0.30f); }   // spec 2026-12-23: the refrigerator card's priors
    else { o.w = pos(1.95f, 0.35f); o.d = pos(0.92f, 0.08f); o.H = pos(0.85f, 0.07f); }
    o.yaw = float(g() % 4) * float(M_PI) / 2;
    std::uniform_real_distribution<float> u(-0.3f, 0.3f);
    const float a = u(g), b = u(g);
    const Vector2f back(-std::sin(o.yaw), std::cos(o.yaw)), side(std::cos(o.yaw), std::sin(o.yaw));   // local +y, +x
    o.c = wall ? Vector2f(a * side + (kHalf - 0.05f - o.d / 2) * back) : Vector2f(a * side + b * back);
    return o;
}

// MV_CYL sets B and C (spec 2026-12-23-cylinder-primitive, Data and test), seeded key({11, id}) as the box draws.
//  B (bottle): a table, a rendered SceneBox 0.8 x 0.6 x 0.75 m, against the back wall; the bottle at a uniform point of its top at least r
//      inside the edges; r ~ N(0.031, 0.005), own height ~ N(0.20, 0.03). The table is an occluder (label 100+, LiDAR hits, not in the mask).
//  C (floor): free placement as the free boxes; r ~ U(0.15, 0.30), H ~ U(0.40, 0.90).
// Stated draws: the spreads are the spec's test draws, not measurements.
constexpr float kTableW = 0.8f, kTableD = 0.6f, kTableH = 0.75f;
static Obj draw_cyl(int id, bool bottle)
{
    std::mt19937_64 g(key({11, std::uint64_t(id)}));
    std::normal_distribution<float> n; std::uniform_real_distribution<float> u01(0.0f, 1.0f), u(-0.3f, 0.3f);
    Obj o; o.sofa = false; o.yaw = 0.0f;
    const float a = u(g), b = u(g);
    const Vector2f back(0.0f, 1.0f), side(1.0f, 0.0f);   // yaw 0
    float r, z0 = 0.0f, top; Vector2f c;
    if (bottle)
    {
        r = 0.031f + 0.005f * n(g);
        const float own = 0.20f + 0.03f * n(g);
        const Vector2f tc = a * side + (kHalf - 0.05f - kTableD / 2) * back;
        o.nbx.push_back({tc, 0.0f, kTableW, kTableD, kTableH});
        c = tc + Vector2f((u01(g) - 0.5f) * (kTableW - 2 * r), (u01(g) - 0.5f) * (kTableD - 2 * r));
        z0 = kTableH; top = kTableH + own;
    }
    else
    {
        r = 0.15f + 0.15f * u01(g);
        top = 0.40f + 0.50f * u01(g);
        c = a * side + b * back;
    }
    o.cyl.push_back({c, r, z0, top}); o.c = c; o.w = o.d = 2.0f * r; o.H = top;
    return o;
}

// ── masks ──
struct Fault { std::string name; char kind; float level; };
static const std::vector<Fault> kFaults{{"M0", '0', 0}, {"MC75", 'C', 0.75f}, {"MC50", 'C', 0.50f}, {"MB4", 'B', 4}, {"MB8", 'B', 8},
                                        {"MB16", 'B', 16}, {"MO8", 'O', 8}, {"MO16", 'O', 16}, {"MP", 'P', 0}, {"BAD", 'X', 0.5f}};
struct Look
{
    Pose tru, bel;
    std::vector<Vector3f> pts;          // believed room frame (after the producer's filters)
    std::vector<Vector3f> cam_pts;
    std::vector<Eigen::Vector2f> pt_px, pixels;
    float trunc = 0, range = 0;
    std::vector<Vector3f> beam_dir;     // LiDAR directions in the true room frame and noise-free ranges
    std::vector<float> beam_r;
    std::vector<std::vector<Vector3f>> sweeps_body;   // recorded LiDAR sweeps, body frame (webots_masks.cpp); empty = ray-cast above
};
// what webots_masks.cpp changes; the defaults are this experiment's
static std::string g_label = "sofa"; static int g_class_id = 57;
static Vector2f g_interior{0, 0};
static bool  g_cyl = false;       // MV_CYL: a CylinderBelief runs beside the box instance and staging reads ITS estimate
static float g_cyl_base = -1.0f;  // MV_CYL=bottle: the support's top the cylinder rests on (m); < 0 = floor
static std::string g_dump_as;   // non-empty + Model.ReplayDump: the run's dump is moved here (truth-stationary test)
static std::vector<Vector2f> g_room{{-kHalf, -kHalf}, {kHalf, -kHalf}, {kHalf, kHalf}, {-kHalf, kHalf}};
static Pose robot_for_camera(const Vector2f& cam, float yaw) { Pose p; p.yaw = yaw; p.xy = cam - kZedY * p.fwd(); return p; }
static float bearing_yaw(const Vector2f& d) { return std::atan2(-d.x(), d.y()); }   // yaw whose forward axis is d

struct Rendered { cv::Mat label; cv::Mat_<float> depth; };   // label 0 = room, k = part k−1
static Rendered render(const Obj& o, const Pose& p)
{
    const auto bx = o.boxes(); const auto wl = walls(); const Vector3f c = p.cam();
    auto bxn = bx; bxn.insert(bxn.end(), o.nbx.begin(), o.nbx.end());   // neighbours labelled 100 + j, outside the sofa's part labels
    Rendered r{cv::Mat(kH, kW, CV_8U, cv::Scalar(0)), cv::Mat_<float>(kH, kW, 0.0f)};
    for (int v = 0; v < kH; ++v)
        for (int u = 0; u < kW; ++u)
        {
            const float x = (float(u) - kW / 2) / kF, z = (kH / 2 - float(v)) / kF;
            const Vector2f h = x * p.right() + p.fwd(); const Vector3f d(h.x(), h.y(), z);   // t = optical-axis depth
            float best = rc::test::first_hit(c, d, {}, wl, true); int lab = 0;
            for (std::size_t k = 0; k < bxn.size(); ++k)
                if (const float t = rc::test::first_hit(c, d, std::span(&bxn[k], 1), {}, false); t < best) { best = t; lab = k < bx.size() ? int(k) + 1 : 100 + int(k - bx.size()); }
            if (const float t = rc::test::first_hit_cyl(c, d, o.cyl); t < best) { best = t; lab = 1; }   // MV_CYL: the cylinder, label 1
            r.label.at<std::uint8_t>(v, u) = std::uint8_t(lab); r.depth(v, u) = best;
        }
    return r;
}
// retina graph_publisher.cpp's two point filters (radius outlier 3 cm / 4 neighbours, 3 m foreground band)
static std::vector<int> producer_filter(const std::vector<Vector3f>& g)
{
    constexpr float R = 0.03f;
    std::map<std::array<int, 3>, std::vector<int>> grid;
    const auto cell = [](const Vector3f& p) { return std::array<int, 3>{int(std::floor(p.x() / R)), int(std::floor(p.y() / R)), int(std::floor(p.z() / R))}; };
    for (int i = 0; i < int(g.size()); ++i) grid[cell(g[i])].push_back(i);
    std::vector<int> keep;
    for (int i = 0; i < int(g.size()); ++i)
    {
        const auto b = cell(g[i]); int n = 0;
        for (int dx = -1; dx <= 1 and n < 4; ++dx) for (int dy = -1; dy <= 1 and n < 4; ++dy) for (int dz = -1; dz <= 1 and n < 4; ++dz)
            if (const auto it = grid.find({b[0] + dx, b[1] + dy, b[2] + dz}); it != grid.end())
                for (int j : it->second) if (j != i and (g[i] - g[j]).squaredNorm() <= R * R and ++n >= 4) break;
        if (n >= 4) keep.push_back(i);
    }
    if (keep.size() >= 8)
    {
        std::vector<float> dep; for (int i : keep) dep.push_back(g[i].y());
        std::nth_element(dep.begin(), dep.begin() + dep.size() / 10, dep.end());
        const float mx = dep[dep.size() / 10] + 3.0f;
        std::erase_if(keep, [&](int i) { return g[i].y() > mx; });
    }
    return keep;
}
static cv::Mat shift_mask(const cv::Mat& m, float d)   // d > 0 outward, < 0 inward (px, Euclidean)
{
    if (d == 0) return m;
    cv::Mat dist, res;
    cv::distanceTransform(d > 0 ? cv::Mat(m == 0) : cv::Mat(m > 0), dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    res = d > 0 ? cv::Mat(dist <= d) : cv::Mat(dist > -d);
    return res;
}

struct ViewSet { std::string name; std::vector<float> deg; };
static const std::vector<ViewSet> kViews{{"V1", {0}}, {"V3", {0, 45, -45}}, {"V5", {0, 45, 80, -45, -80}}, {"V8", {0, 45, 90, 135, 180, 225, 270, 315}}};

static Look make_look(const Obj& o, int id, int place, int view, int k, float deg, const Fault& fl, bool pose_err = true, bool lidar = true)
{
    const float a = deg * float(M_PI) / 180.0f;
    const Vector2f back(-std::sin(o.yaw), std::cos(o.yaw)), side(std::cos(o.yaw), std::sin(o.yaw));
    const Vector2f dir = -std::cos(a) * back + std::sin(a) * side;   // centre → camera; 0° = the front
    // the whole object in the image with the largest boundary shift (16 px) to spare: step back from 2.4 m until it is
    float r = kRange;
    std::vector<Vector3f> corners;
    for (const auto& b : o.boxes()) for (int i = 0; i < 8; ++i)
    {
        const Vector2f l((i & 1 ? 0.5f : -0.5f) * b.w, (i & 2 ? 0.5f : -0.5f) * b.h);
        const Vector2f q = b.c + Vector2f(std::cos(b.yaw) * l.x() - std::sin(b.yaw) * l.y(), std::sin(b.yaw) * l.x() + std::cos(b.yaw) * l.y());
        corners.emplace_back(q.x(), q.y(), i & 4 ? b.H : 0.0f);
    }
    const auto whole = [&](float rr)
    {
        const Pose p = robot_for_camera(o.c + rr * dir, bearing_yaw(-dir));
        return std::ranges::all_of(corners, [&](const Vector3f& q)
        {
            const Vector3f b = p.to_body(q); const float y = b.y() - kZedY; if (y < 0.2f) return false;
            return std::abs(b.x() / y * kF) < kW / 2 - 18 and std::abs((q.z() - kCamZ) / y * kF) < kH / 2 - 18;
        });
    };
    for (const auto& q : o.cyl)   // MV_CYL: the corners of the cylinder's bounding box (w = d = 2r), z0..top
        for (int i = 0; i < 8; ++i) corners.emplace_back(q.c.x() + (i & 1 ? q.r : -q.r), q.c.y() + (i & 2 ? q.r : -q.r), i & 4 ? q.z1 : q.z0);
    while (not whole(r)) r += 0.05f;
    float yaw = bearing_yaw(-dir);
    std::mt19937_64 gm(key({22, std::uint64_t(id), std::uint64_t(place), std::uint64_t(view), std::uint64_t(k)}));   // mask draws, paired over levels
    std::normal_distribution<float> n; std::uniform_real_distribution<float> u01;
    const float z_b = n(gm); const bool left = u01(gm) < 0.5f; const int part = int(gm() % 3);
    if (fl.kind == 'C')
    {   // turn away until the image border lies at the wanted fraction of the object's bearing span
        const Vector2f cam = o.c + r * dir; float lo = 9, hi = -9;
        for (const auto& q : corners)
        { const Vector2f d = q.head<2>() - cam; const float b = std::remainder(bearing_yaw(d) - yaw, 2 * float(M_PI)); lo = std::min(lo, b); hi = std::max(hi, b); }
        const float half = std::atan(0.5f * kW / kF);
        yaw += left ? (lo + fl.level * (hi - lo)) - half : (hi - fl.level * (hi - lo)) + half;
    }
    Look L; L.tru = robot_for_camera(o.c + r * dir, yaw); L.bel = L.tru;
    if (pose_err)
    {
        std::mt19937_64 gp(key({33, std::uint64_t(id), std::uint64_t(place), std::uint64_t(view), std::uint64_t(k)}));
        std::normal_distribution<float> m;
        L.bel.xy += kPosSd * Vector2f(m(gp), m(gp)); L.bel.yaw += kYawSd * m(gp);
    }
    const auto R = render(o, L.tru);
    cv::Mat m = (R.label > 0) & (R.label < 100);   // the sofa's own parts only
    if (fl.kind == 'B') m = shift_mask(m, fl.level * z_b);
    if (fl.kind == 'O') m = shift_mask(m, fl.level);
    if (fl.kind == 'P' and o.sofa) m.setTo(0, R.label == (part == 0 ? 2 : part == 1 ? 3 : 4));   // the back, or one arm
    const cv::Rect bb = cv::boundingRect(m);
    std::vector<Vector3f> g; std::vector<Eigen::Vector2f> gp; int border = 0;
    for (int v = bb.y; v < bb.y + bb.height; v += 2) for (int c = bb.x; c < bb.x + bb.width; c += 2)
        if (m.at<std::uint8_t>(v, c))
        {
            L.pixels.emplace_back(float(c), float(v)); border += c <= 0 or v <= 0 or c >= kW - 1 or v >= kH - 1;
            const float z = R.depth(v, c); if (not std::isfinite(z)) continue;
            g.emplace_back((float(c) - kW / 2) * z / kF, z, (kH / 2 - float(v)) * z / kF); gp.emplace_back(float(c), float(v));
        }
    L.trunc = L.pixels.empty() ? 0.0f : float(border) / float(L.pixels.size());
    double sz = 0;
    for (int i : producer_filter(g))
    {
        L.cam_pts.push_back(g[i]); L.pt_px.push_back(gp[i]); sz += g[i].y();
        L.pts.push_back(L.bel.to_room({g[i].x(), g[i].y() + kZedY, g[i].z() + kCamZ}));
    }
    L.range = L.pts.empty() ? 0.0f : float(sz / double(L.pts.size()));
    if (lidar)
    {
        auto bx = o.boxes(); bx.insert(bx.end(), o.nbx.begin(), o.nbx.end()); const auto wl = walls(); const Vector3f org = L.tru.helios();
        const double az = out.lidar.az_step_rad; const int na = int(std::lround(2 * M_PI / az));
        for (double e : out.lidar.ring_elev_rad) for (int i = 0; i < na; ++i)
        {
            const Vector3f d(float(std::cos(e) * std::cos(i * az)), float(std::cos(e) * std::sin(i * az)), float(std::sin(e)));
            const float t = o.cyl.empty() ? rc::test::first_hit(org, d, bx, wl, true) : rc::test::first_hit(org, d, bx, o.cyl, wl, true);
            if (std::isfinite(t)) { L.beam_dir.push_back(d); L.beam_r.push_back(t); }
        }
    }
    return L;
}

// ── estimates ──
struct Est { double w = NAN, d = NAN, cx = NAN, cy = NAN, H = NAN, yaw = NAN, sw = NAN, sd = NAN, cxx = NAN, cxy = NAN, cyy = NAN; };
static std::string csv(const Est& e)
{ return std::format("{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.4e},{:.4e},{:.4e}", e.w, e.d, e.cx, e.cy, e.H, e.yaw, e.sw, e.sd, e.cxx, e.cxy, e.cyy); }

struct EngineRun { std::vector<Est> after_look; Est birth; long updates = 0; };
static EngineRun run_engine(const std::vector<Look>& looks, const Vector2f& centre, int frames_per_look, const rc::CountableConfig& cfg0, bool lidar, std::uint64_t noise_key)
{
    rc::CountableConfig cfg = cfg0;
    rc::MaskIngestor ing(nullptr);
    rc::CountableFitter f(nullptr, nullptr, cfg, &ing, nullptr);
    rc::CountableExistence ex(nullptr, cfg);
    rc::capture::SceneTime scene; scene.set_hardware();
    f.set_room_geometry(g_interior, g_room, 1);
    f.room_node_id_ = 1;
    const cv::Mat rgb(kH, kW, CV_8UC3, cv::Scalar(90, 90, 90));
    // stamps start ahead of the wall clock: the fitter's "odometry older than 1 s of wall time is dead" rule then never fires on a slow run
    std::uint64_t t = std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()) + 86400000ull;
    std::mt19937_64 gl(noise_key); std::normal_distribution<float> n;
    EngineRun res; rc::CountableInstance* inst = nullptr; int frame_id = 0; std::size_t sweep_i = 0;
    // MV_CYL: the cylinder belief. The fitter builds the frame inside run_inference and hands it to the dump writer; the writer's tap
    // (a harness hook, unset elsewhere) gives it to the cylinder BEFORE the box belief's own update. The box belief is not the estimate:
    // before every call into the fitter its state is overwritten with the cylinder's (below), so staging reads the cylinder.
    std::unique_ptr<rc::CylinderBelief> cylb;
    struct TapGuard { ~TapGuard() { rc::replay::Writer::tap = nullptr; } } tap_guard;
    if (g_cyl)
        rc::replay::Writer::tap = [&](const rc::CountableFrame& fr)
        {
            if (not cylb)
            {   // the replay's rule (Task 8): the cylinder starts from the box's seed, r = (w + h) / 4, under the dump's params
                const auto& b = inst->ai2_belief.state();
                cylb = std::make_unique<rc::CylinderBelief>(rc::CylinderState{b.cx, b.cy, b.H, 0.25f * (b.w + b.h)}, inst->ai2_belief.params());
            }
            cylb->update(fr);
        };
    const auto stage_from_cylinder = [&]
    {
        if (not cylb) return;
        const auto& c = cylb->state();
        inst->ai2_belief.set_state({c.cx, c.cy, c.H, 2.0f * c.r, 2.0f * c.r, 0.0f});
        rc::CountableState ms = inst->model.state();
        ms.cx = c.cx; ms.cy = c.cy; ms.countable_height = c.H; ms.w = ms.h = 2.0f * c.r; ms.yaw = 0.0f;
        ms.leg_length = std::max(0.05f, c.H - rc::CountableModel::TOP_THICKNESS);
        inst->model.set_state(ms);
    };
    const auto state = [&]
    {
        const auto& s = inst->ai2_belief.state(); const auto& P = inst->ai2_belief.covariance();
        return Est{s.w, s.h, s.cx, s.cy, s.H, s.yaw, std::sqrt(double(P(3, 3))), std::sqrt(double(P(4, 4))), P(0, 0), P(0, 1), P(1, 1)};
    };
    const auto cycle = [&](const Look* L)   // SpecificWorker's order
    {
        t += 100; out.stamp = t; scene.observe_wall(t);
        auto& pkt = ing.mutable_packet();
        if (L)
        {
            pkt = {}; pkt.valid = true; pkt.frame_id = ++frame_id; pkt.timestamp_ms = t;
            pkt.support_points = L->pts; pkt.support_points_cam = L->cam_pts; pkt.mask_pixels = L->pixels;
            rc::MaskIngestor::MaskSlice s; s.label = g_label; s.class_id = g_class_id; s.confidence = 0.9f; s.centroid_in_target = true;
            Vector3f lo = Vector3f::Constant(1e9f), hi = -lo; Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            for (const auto& p : L->pts) { lo = lo.cwiseMin(p); hi = hi.cwiseMax(p); sum += p.cast<double>(); }
            s.centroid = (sum / double(L->pts.size())).cast<float>(); s.bbox_min = lo; s.bbox_max = hi;
            s.support_end = L->pts.size(); s.pixel_end = L->pixels.size(); s.trunc_frac = L->trunc; s.range = L->range;
            Eigen::Vector2d c = Eigen::Vector2d::Zero(); for (const auto& q : L->pixels) c += q.cast<double>();
            c /= double(L->pixels.size());
            s.centroid_radius = float(std::hypot((c.x() - kW / 2) / kF, (c.y() - kH / 2) / kF));
            s.timestamp_ms = t; s.node_index = 0; pkt.slices = {s};
        }
        f.clear_lidar_sweep();
        if (L and lidar)
        {
            std::vector<Vector3f> sw; sw.reserve(L->beam_r.size()); const Vector3f o = L->tru.helios();
            if (not L->sweeps_body.empty()) for (const auto& b : L->sweeps_body[sweep_i++ % L->sweeps_body.size()]) sw.push_back(L->bel.to_room(b));
            for (std::size_t i = 0; i < L->beam_r.size(); ++i)
                sw.push_back(L->bel.to_room(L->tru.to_body(o + (L->beam_r[i] + kLidarSigma * n(gl)) * L->beam_dir[i])));
            f.set_lidar_sweep(sw, L->bel.helios(), t);
        }
        f.clear_rgb_frame(); if (L) f.set_rgb_frame(rgb, t);
        f.set_scene_clock(scene); f.update_ego_motion();
        if (L and not inst)
        {   // CountableFitter::ensure_instance without the node
            rc::CountableState s0; const auto& c = pkt.slices[0].centroid;
            s0.cx = c.x(); s0.cy = c.y(); s0.yaw = 0; s0.w = cfg.ai2_prior_footprint_m; s0.h = cfg.ai2_prior_depth_m; s0.countable_height = cfg.ai2_prior_height_m;
            s0.leg_length = std::max(0.05f, s0.countable_height - rc::CountableModel::TOP_THICKNESS);
            rc::CountableInstance i; i.node_id = 100; i.node_name = g_label + "_1"; i.model = rc::CountableModel(s0, f.make_model_params());
            auto p0 = i.ai2_belief.params(); p0.set_span(cfg.birth_span());
            if (g_cyl_base >= 0.0f)
            {   // ⚠ the spec's flagged stand-in: the table top as a support with σ = 1 cm (a table belief's RT z variance stands there)
                auto sp = p0.span(); sp.extent_m = -1.0f; sp.rests = true; p0.set_span(sp);
            }
            i.ai2_belief.set_params(p0);
            if (g_cyl_base >= 0.0f) i.ai2_belief.set_support_base(g_cyl_base, 0.01f * 0.01f); i.subtype = cfg.concept_class;
            i.class_belief = rc::exist::ExistenceBelief(rc::countable::logit(cfg.class_p_label_true), cfg.existence_logodds_max);
            i.label_prior_L = rc::countable::logit(cfg.class_p_label_true);
            f.instances().emplace(100, std::move(i)); inst = &f.instances().at(100);
        }
        if (inst)
        {
            ++inst->processed_cycles; ++inst->frames_since_detection;
            if (L)
            {
                inst->fit_looks.add(t, scene, cfg.look_acf);
                const auto cell = ex.view_cell_at({inst->model.state().cx, inst->model.state().cy});
                inst->fit_cam_w.weigh(cell ? inst->fit_cam_cell_looks[*cell] : inst->fit_cam_looks_nocell, t, scene, cfg.look_acf);
                stage_from_cylinder();
                auto obs = f.observe_slice(*inst, 0);
                if (obs.has_fresh_data) { f.run_inference(*inst, obs); ++res.updates; }
                inst->last_masks_frame_seen = pkt.frame_id;
                if (res.updates == 1) res.birth = state();
            }
            else if (inst->matched_looks >= float(cfg.matched_frames_before_aging))
                stage_from_cylinder(), f.run_inference(*inst, rc::CountableFitter::CountableObservation{});
        }
        rc::countable::pmb::View v; v.hfov = 2.0f * std::atan(0.5f * kW / kF); v.cam = out.believed.at(0, kZedY); v.cam_z = kCamZ;
        const Vector2f fw = out.believed.fwd(); v.heading = std::atan2(fw.y(), fw.x()); ex.set_camera_view(v);
    };
    for (std::size_t k = 0; k < looks.size(); ++k)
    {
        if (k)
        {   // drive round the object at 0.5 m/s, 10 Hz, no masks; the pose error drifts from one look's to the next
            const Pose &A = looks[k - 1].tru, &B = looks[k].tru; const Vector2f c = centre;
            const float a0 = std::atan2(A.xy.y() - c.y(), A.xy.x() - c.x()), da0 = std::remainder(std::atan2(B.xy.y() - c.y(), B.xy.x() - c.x()) - a0, 2 * float(M_PI));
            const float r0 = (A.xy - c).norm(), r1 = (B.xy - c).norm(), dy = std::remainder(B.yaw - A.yaw, 2 * float(M_PI));
            const Vector2f e0 = looks[k - 1].bel.xy - A.xy, e1 = looks[k].bel.xy - B.xy; const float q0 = looks[k - 1].bel.yaw - A.yaw, q1 = looks[k].bel.yaw - B.yaw;
            const int N = std::max(2, int(std::ceil(std::abs(da0) * std::max(r0, r1) / 0.05f)));
            Pose prev = A;
            for (int i = 1; i <= N; ++i)
            {
                const float s = float(i) / float(N), a = a0 + s * da0, r = r0 + s * (r1 - r0);
                Pose p; p.xy = i == N ? B.xy : Vector2f(c + r * Vector2f(std::cos(a), std::sin(a))); p.yaw = A.yaw + s * dy;
                const Vector2f d = p.xy - prev.xy;
                out.twist = {d.dot(prev.right()) * 10.0f, d.dot(prev.fwd()) * 10.0f, std::remainder(p.yaw - prev.yaw, 2 * float(M_PI)) * 10.0f};
                out.believed = p; out.believed.xy += e0 + s * (e1 - e0); out.believed.yaw += q0 + s * (q1 - q0);
                cycle(nullptr); prev = p;
            }
        }
        out.believed = looks[k].bel; out.twist.setZero();
        for (int i = 0; i < 3; ++i) cycle(nullptr);
        for (int i = 0; i < frames_per_look; ++i) cycle(looks[k].pixels.empty() ? nullptr : &looks[k]);   // no mask: nothing this look
        res.after_look.push_back(state());
    }
    if (not g_dump_as.empty() and fs::exists("etc/replay"))
    {   // the fitter names its dumps <node>_<run>_<serial>.bin; this run's is the newest
        fs::path newest; auto t0 = fs::file_time_type::min();
        for (const auto& e : fs::directory_iterator("etc/replay")) if (e.path().extension() == ".bin" and e.last_write_time() >= t0) { t0 = e.last_write_time(); newest = e.path(); }
        if (not newest.empty()) fs::rename(newest, g_dump_as);
    }
    if (cylb)   // a log line only: the dump is the output, and the estimate is not read against the truth here
    {
        const auto& c = cylb->state(); const auto P = cylb->covariance();
        std::print("[mv-cyl] estimate cx={:.4f} cy={:.4f} H={:.4f} r={:.4f}  sd=({:.4f}, {:.4f}, {:.4f}, {:.4f}) cylinder={}\n", c.cx, c.cy, c.H, c.r,
                   std::sqrt(P(0, 0)), std::sqrt(P(1, 1)), std::sqrt(P(2, 2)), std::sqrt(P(3, 3)), cylb->params().cylinder);
    }
    return res;
}

// (4) reference: every mask point of every look, smallest rectangle on the room axes, longer side = w
static Est reference(const std::vector<Look>& looks)
{
    Vector2f lo(1e9f, 1e9f), hi(-1e9f, -1e9f);
    for (const auto& L : looks) for (const auto& p : L.pts) { lo = lo.cwiseMin(p.head<2>()); hi = hi.cwiseMax(p.head<2>()); }
    const Vector2f e = hi - lo; Est r; r.w = e.maxCoeff(); r.d = e.minCoeff(); r.cx = 0.5 * (lo.x() + hi.x()); r.cy = 0.5 * (lo.y() + hi.y()); return r;
}

// (5) per-look box. Sides 0..3 = −x, +x, −y, +y of the room. Kind by cos(outward normal, direction to the camera): three equal 60° sectors.
enum { kFacing, kLateral, kFar };
struct Side { bool ok = false; int kind = 0; float pos = 0; };
struct Table { std::array<double, 3> bias{}, var{1, 1, 1}; std::array<int, 3> n{}; };
static std::array<Side, 4> look_sides(const Look& L, bool sofa, float yaw)
{
    std::array<Side, 4> S;
    // points a known room surface explains (floor, walls) within 3σ of range + pose noise are not the object's
    struct Ext { float v; Eigen::Vector2f px; }; std::array<Ext, 4> ext{{{1e9f, {}}, {-1e9f, {}}, {1e9f, {}}, {-1e9f, {}}}};
    float top = 0; const Vector2f cam = L.bel.cam().head<2>(); int n = 0;
    for (std::size_t i = 0; i < L.pts.size(); ++i)
    {
        const auto& p = L.pts[i]; const float r = (p.head<2>() - L.bel.xy).norm(), s3 = 3.0f * std::hypot(kPosSd, kYawSd * r);
        if (p.z() < 3.0f * kPosSd or kHalf - std::abs(p.x()) < s3 or kHalf - std::abs(p.y()) < s3) continue;
        ++n; top = std::max(top, p.z());
        for (int a = 0; a < 2; ++a)
        { if (p(a) < ext[2 * a].v) ext[2 * a] = {p(a), L.pt_px[i]}; if (p(a) > ext[2 * a + 1].v) ext[2 * a + 1] = {p(a), L.pt_px[i]}; }
    }
    if (n == 0) return S;
    // the class's mean solid, put where this look saw it, says which sides an own nearer surface hides
    const bool w_on_x = std::abs(std::cos(yaw)) > 0.5f; const float mw = 1.95f, md = 0.92f;
    const Vector2f half = 0.5f * (w_on_x ? Vector2f(mw, md) : Vector2f(md, mw)); Vector2f c;
    for (int a = 0; a < 2; ++a)
    {
        const float mid = 0.5f * (ext[2 * a].v + ext[2 * a + 1].v), dc = cam(a) - mid, r = (cam - Vector2f(0.5f * (ext[0].v + ext[1].v), 0.5f * (ext[2].v + ext[3].v))).norm();
        c(a) = dc / r > 0.5f ? ext[2 * a + 1].v - half(a) : dc / r < -0.5f ? ext[2 * a].v + half(a) : mid;
    }
    Obj m{mw, md, top, c, yaw, sofa}; const auto bx = m.boxes(); const Vector3f o = L.bel.cam(); const Vector2f u = (cam - c).normalized();
    for (int k = 0; k < 4; ++k)
    {
        const int a = k / 2; const float sg = k % 2 ? 1.0f : -1.0f, cs = sg * u(a);
        S[k].kind = cs > 0.5f ? kFacing : cs < -0.5f ? kFar : kLateral; S[k].pos = ext[k].v;
        const auto& q = ext[k].px; if (q.x() < 2 or q.y() < 2 or q.x() >= kW - 2 or q.y() >= kH - 2) continue;   // cut there (pixel grid 2)
        bool seen = false;
        for (const auto& b : bx)
        {
            const bool wx = std::abs(std::cos(b.yaw)) > 0.5f; const Vector2f h = 0.5f * (wx ? Vector2f(b.w, b.h) : Vector2f(b.h, b.w));
            if (std::abs(b.c(a) + sg * h(a) - (c(a) + sg * half(a))) > 1e-3f) continue;   // this part does not reach that side
            for (int i = 0; i <= 20 and not seen; ++i) for (int j = 0; j <= 20 and not seen; ++j)
            {
                Vector3f p; p(a) = b.c(a) + sg * h(a); p(1 - a) = b.c(1 - a) + (float(i) / 10.0f - 1.0f) * h(1 - a) * 0.999f; p.z() = b.H * float(j) / 20.0f;
                const Vector3f d = p - o; seen = rc::test::first_hit(o, d, bx, {}, false) > 0.999f;
            }
        }
        S[k].ok = seen;
    }
    return S;
}
struct BoxFilter   // state (cx, cy, w, d); each measured side is linear in it
{
    Eigen::Vector4d x; Eigen::Matrix4d P = Eigen::Matrix4d::Zero(); bool w_on_x;
    explicit BoxFilter(float yaw) : x(0, 0, 1.95, 0.92), w_on_x(std::abs(std::cos(yaw)) > 0.5f)
    { P.diagonal() << 64.0 / 12, 64.0 / 12, 0.35 * 0.35, 0.08 * 0.08; }
    void add(const std::array<Side, 4>& S, const Table& T)
    {
        for (int k = 0; k < 4; ++k) if (S[k].ok)
        {
            Eigen::RowVector4d h = Eigen::RowVector4d::Zero(); const int a = k / 2; const double sg = k % 2 ? 1 : -1;
            h(a) = 1; h((a == 0) == w_on_x ? 2 : 3) = 0.5 * sg;
            const double z = S[k].pos - sg * T.bias[S[k].kind], s = h * P * h.transpose() + T.var[S[k].kind];
            const Eigen::Vector4d K = P * h.transpose() / s; x += K * (z - h * x); P = (P - K * h * P).eval(); P = 0.5 * (P + P.transpose()).eval();
        }
    }
    Est est() const { return {x(2), x(3), x(0), x(1), NAN, NAN, std::sqrt(P(2, 2)), std::sqrt(P(3, 3)), P(0, 0), P(0, 1), P(1, 1)}; }
};
static std::array<float, 4> true_sides(const Obj& o)
{
    const bool wx = std::abs(std::cos(o.yaw)) > 0.5f; const float hx = 0.5f * (wx ? o.w : o.d), hy = 0.5f * (wx ? o.d : o.w);
    return {o.c.x() - hx, o.c.x() + hx, o.c.y() - hy, o.c.y() + hy};
}

// ── S2: nightstand neighbours (spec 2026-12-22-contact-constraints-joint-solve-design.md §5) ──
// size from common/concept_manifest/nightstand.concept.toml: [prior.footprint] mean_m = 0.51 (w and h), [prior.height] mean_m = 0.62
constexpr float kNbSize = 0.51f, kNbH = 0.62f;
struct NbTruth { rc::test::SceneBox box; Vector2f toward_sofa; };   // toward_sofa: unit room axis from the neighbour to the sofa
static std::vector<NbTruth> add_neighbours(const Obj& o, int id)
{
    std::mt19937_64 g(key({55, std::uint64_t(id)}));
    std::uniform_real_distribution<float> gap(0.02f, 0.10f);
    const int s0 = int(g() % 2); const float g0 = gap(g), g1 = gap(g);
    const Vector2f back(-std::sin(o.yaw), std::cos(o.yaw)), side(std::cos(o.yaw), std::sin(o.yaw));
    std::vector<NbTruth> r;
    const auto one = [&](float sg, float gp)
    {
        const Vector2f c = o.c + sg * (0.5f * o.w + gp + 0.5f * kNbSize) * side + (0.5f * o.d - 0.5f * kNbSize) * back;   // same 5 cm stand-off
        Vector2f tow = -sg * side; tow = std::abs(tow.x()) > 0.5f ? Vector2f(tow.x() > 0 ? 1.0f : -1.0f, 0.0f) : Vector2f(0.0f, tow.y() > 0 ? 1.0f : -1.0f);
        r.push_back({{c, o.yaw, kNbSize, kNbSize, kNbH}, tow});
    };
    if (id < 10) one(s0 ? 1.0f : -1.0f, g0); else { one(1.0f, g0); one(-1.0f, g1); }
    return r;
}
static void write_nb_files(const fs::path& dir, const std::string& stem, const fs::path& manifest, const std::vector<NbTruth>& nb, int id)
{
    constexpr double rad = M_PI / 180.0, sd[6] = {0.034, 0.034, 0.10, 0.06, 0.06, 0.53 * rad};
    const auto put = [&](const char* file, const std::array<double, 6>& th, const std::array<double, 6>& s)
    {
        std::ofstream f(dir / file, std::ios::app); f.imbue(std::locale::classic());
        f << std::format("{} {} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f}\n", stem, manifest.string(),
                         th[0], th[1], th[2], th[3], th[4], th[5], s[0], s[1], s[2], s[3], s[4], s[5]);
    };
    for (std::size_t k = 0; k < nb.size(); ++k)
    {
        const auto& b = nb[k].box; const std::array<double, 6> t{b.c.x(), b.c.y(), b.H, b.w, b.h, b.yaw};
        put("neighbours_true.txt", t, {});
        std::mt19937_64 g(key({56, std::uint64_t(id), k})); std::normal_distribution<double> n;
        auto e = t; for (int i = 0; i < 6; ++i) e[std::size_t(i)] += sd[i] * n(g);
        const std::array<double, 6> S{sd[0], sd[1], sd[2], sd[3], sd[4], sd[5]};
        put("neighbours_est.txt", e, S);
        auto sh = t; auto ss = S;
        sh[0] += 0.05 * nb[k].toward_sofa.x(); sh[1] += 0.05 * nb[k].toward_sofa.y();
        if (std::abs(nb[k].toward_sofa.x()) > 0.5f) ss[0] = 0.05; else ss[1] = 0.05;
        put("neighbours_shift.txt", sh, ss);
    }
}
static void write_png(const std::string& path, const Obj& o, const Pose& p)
{
    const auto R = render(o, p); cv::Mat img(kH, kW, CV_8UC3);
    for (int v = 0; v < kH; ++v) for (int u = 0; u < kW; ++u)
    {
        const int l = R.label.at<std::uint8_t>(v, u);
        img.at<cv::Vec3b>(v, u) = l == 0 ? cv::Vec3b(40, 40, 40) : l < 100 ? cv::Vec3b(uchar(90 + 40 * l), uchar(200 - 30 * l), 60) : l == 100 ? cv::Vec3b(60, 60, 255) : cv::Vec3b(255, 120, 60);
    }
    cv::imwrite(path, img);
}

// ── configuration: the live sofa files, in a sandbox laid out as the repository ──
static rc::CountableConfig load(const fs::path& box, const fs::path& manifests, const fs::path& cfg_file, const fs::path& card, bool sofa)
{
    fs::create_directories(box / "common"); fs::create_directories(box / "sofa_concept" / "etc");
    fs::copy(manifests, box / "common" / "concept_manifest", fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    std::ifstream in(card); std::string txt((std::istreambuf_iterator<char>(in)), {});
    if (const auto sp = txt.find("\n[shape]"); not sofa and sp != std::string::npos) txt.resize(sp + 1);   // the solid truth gets the same card without its parts: a matching model
    std::ofstream(box / "common" / "concept_manifest" / "sofa.concept.toml") << txt;
    fs::copy_file(cfg_file, box / "sofa_concept" / "etc" / "config.toml", fs::copy_options::overwrite_existing);
    fs::current_path(box / "sofa_concept");
    ConfigLoader cl; cl.load("etc/config.toml");
    auto c = rc::load_countable_config(cl); c.replay_dump = false; return c;
}
static bool read_table(const fs::path& p, std::array<Table, 2>& T)
{
    std::ifstream f(p); std::string l; int rows = 0;
    while (std::getline(f, l))
    {
        if (l.empty() or l[0] == '#') continue;
        std::vector<double> v; const char *b = l.data(), *e = b + l.size();
        while (b < e) { double x = 0; const auto r = std::from_chars(b, e, x); if (r.ec != std::errc{}) return false; v.push_back(x); b = r.ptr + 1; }
        if (v.size() != 5) return false;
        auto& t = T[std::size_t(v[0])]; const auto k = std::size_t(v[1]); t.n[k] = int(v[2]); t.bias[k] = v[3]; t.var[k] = v[4]; ++rows;
    }
    return rows == 6;
}

#ifndef MULTIVIEW_NO_MAIN
int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    const std::vector<std::string> A(argv + 1, argv + argc);
    if (A.size() < 6) { std::print(stderr, "usage: multiview MODE MANIFEST_DIR CONFIG CARD SENSOR_FILE OUT_DIR [SHARD NSHARDS]\n"); return 2; }
    const std::string mode = A[0]; const fs::path man = fs::absolute(A[1]), cfgf = fs::absolute(A[2]), card = fs::absolute(A[3]), sens = fs::absolute(A[4]), od = fs::absolute(A[5]);
    const int shard = A.size() > 7 ? std::stoi(A[6]) : 0, nsh = A.size() > 7 ? std::stoi(A[7]) : 1;
    { std::ifstream f(sens); std::string t((std::istreambuf_iterator<char>(f)), {}), err; if (not rc::replay::parse_lidar_sensor(t, out.lidar, err)) { std::print(stderr, "{}\n", err); return 2; } }
    fs::create_directories(od);
    if (mode == "--check")
    {
        double worst = 0; long xr = 0, tot = 0; double wpx = 0; int whole = 0, looks_n = 0;
        for (int id = 0; id < 20; ++id)
        {
            const Obj o = draw_obj(id, false, false); std::vector<Look> Ls;
            Ls.resize(8); { std::vector<std::jthread> pool; for (int k = 0; k < 8; ++k) pool.emplace_back([&, k] { Ls[std::size_t(k)] = make_look(o, id, 1, 3, k, kViews[3].deg[std::size_t(k)], kFaults[0], false, false); }); }
            const Est r = reference(Ls);
            const double L = std::max(o.w, o.d), S = std::min(o.w, o.d);
            worst = std::max({worst, std::abs(r.w - L), std::abs(r.d - S), std::abs(r.cx - o.c.x()), std::abs(r.cy - o.c.y())});
            rc::CountableProjection pr(nullptr, nullptr, nullptr, "sofa");
            for (const auto& l : Ls)
            {
                out.believed = l.bel; const Eigen::Matrix4f zTr = pr.room_T_zed_matrix(0)->inverse().cast<float>();
                for (std::size_t i = 0; i < l.pts.size(); i += 7)
                { const auto q = pr.project_to_zed(zTr, l.pts[i], kW, kH); wpx = std::max(wpx, q ? double((q->head<2>() - l.pt_px[i]).norm()) : 1e9); }
                std::vector<cv::Point2f> cs; const auto b = o.boxes()[0];
                for (int i = 0; i < 8; ++i)
                {
                    const Vector2f v((i & 1 ? .5f : -.5f) * b.w, (i & 2 ? .5f : -.5f) * b.h);
                    const Vector3f p(b.c.x() + std::cos(b.yaw) * v.x() - std::sin(b.yaw) * v.y(), b.c.y() + std::sin(b.yaw) * v.x() + std::cos(b.yaw) * v.y(), i & 4 ? b.H : 0.0f);
                    if (const auto q = pr.project_to_zed(zTr, p, kW, kH)) cs.emplace_back(q->x(), q->y());
                }
                whole += cs.size() == 8; ++looks_n; std::vector<cv::Point2f> hull; cv::convexHull(cs, hull); const auto R = render(o, l.tru);
                for (int v = 0; v < kH; ++v) for (int u = 0; u < kW; ++u)
                {
                    const bool in = R.label.at<std::uint8_t>(v, u) > 0; tot += in; const double d = cv::pointPolygonTest(hull, cv::Point2f(float(u), float(v)), true);
                    xr += std::abs(d) > 0.05 and (d > 0) != in;
                }
            }
        }
        std::print("reference, perfect masks, 8 views, solid, no pose error: worst error {:.4f} m\nre-projection of mask points: worst {:.4f} px\n"
                   "mask vs projected outline: {} pixels differ of {} (0.05 px tolerance)\nwhole object in the image: {} of {}\n", worst, wpx, xr, tot, whole, looks_n);
        return worst < 0.035 and wpx < 0.05 and xr == 0 and whole == looks_n ? 0 : 1;
    }
    if (mode == "--table")
    {   // 40 OTHER objects (ids 1000..1039), MB 8 px; written once, then frozen
        std::ofstream f(od / "side_table.csv"); f << "# shape(0 solid,1 sofa),kind(0 facing,1 lateral,2 far),n,bias_m(outward),var_m2\n";
        for (int sh = 0; sh < 2; ++sh)
        {
            std::array<std::vector<double>, 3> e;
            std::vector<std::jthread> pool; std::array<std::vector<std::array<double, 3>>, 40> per;
            const auto one = [&](int id) { for (int pl = 0; pl < 2; ++pl) for (int vi : {2, 3}) if (vi == 2 or pl == 1)
            {
                const Obj o = draw_obj(id, sh == 1, pl == 0); const auto ts = true_sides(o);
                for (std::size_t k = 0; k < kViews[vi].deg.size(); ++k)
                {
                    const auto S = look_sides(make_look(o, id, pl, vi, int(k), kViews[vi].deg[k], kFaults[4], true, false), o.sofa, o.yaw);
                    for (int s = 0; s < 4; ++s) if (S[s].ok) per[std::size_t(id - 1000)].push_back({double(S[s].kind), (S[s].pos - ts[s]) * (s % 2 ? 1.0 : -1.0), 0.0});
                }
            } };
            for (int w = 0; w < 24; ++w) pool.emplace_back([&, w] { for (int id = 1000 + w; id < 1040; id += 24) one(id); });
            pool.clear();
            for (const auto& v : per) for (const auto& q : v) e[std::size_t(q[0])].push_back(q[1]);
            for (int k = 0; k < 3; ++k)
            {
                double m = 0, v = 0; for (double x : e[k]) m += x; m /= double(e[k].size()); for (double x : e[k]) v += (x - m) * (x - m); v /= double(e[k].size() - 1);
                const auto l = std::format("{},{},{},{:.6f},{:.8f}\n", sh, k, e[k].size(), m, v); f << l; std::print("{}", l);
            }
        }
        return 0;
    }
    const bool dump = mode == "--dump";
    if (not dump and mode != "--run") return 2;
    std::array<Table, 2> T; if (not read_table(od / "side_table.csv", T)) { std::print(stderr, "no side table\n"); return 2; }
    std::ofstream f(od / std::format("part_{:03d}.csv", shard)); long job = 0;
    f << "shape,place,view,mask,sofa,look,est,w,d,cx,cy,H,yaw,sw,sd,cxx,cxy,cyy\n";
    for (int sh = 0; sh < 2; ++sh)
    {
        const fs::path box = od / std::format("box_{:03d}_{}", shard, sh);
        rc::CountableConfig cfg = load(box, man, cfgf, card, sh == 1); cfg.replay_dump = dump;
        const char* dd = std::getenv("MV_DUMP_DIR");
        const bool nbm = dd and std::getenv("MV_NEIGHBOURS") and std::string(std::getenv("MV_NEIGHBOURS")) == "1";   // S2: wall sofas + nightstand neighbours   // truth-stationary test: only sofa shape, M0, V5, with a named dump per run
        const bool solid = dd and std::getenv("MV_SOLID") and std::string(std::getenv("MV_SOLID")) == "1";   // spec 2026-12-23: fridge-shaped boxes
        const std::string mvc = dd and std::getenv("MV_CYL") ? std::getenv("MV_CYL") : "";   // spec 2026-12-23-cylinder-primitive: sets B (bottle) / C (floor)
        const bool cylm = not mvc.empty();
        if (cylm and mvc != "bottle" and mvc != "floor") { std::print(stderr, "MV_CYL is bottle or floor\n"); return 2; }
        g_cyl = cylm; g_cyl_base = mvc == "bottle" ? kTableH : -1.0f;
        if (cylm) { g_label = mvc == "bottle" ? "bottle" : "cylinder"; }
        if (dd) { if (sh != (solid or cylm ? 0 : 1)) continue; cfg.replay_dump = true; }
        for (int id = 0; id < (dump ? 1 : 20); ++id) for (int pl = 0; pl < 2; ++pl) for (int vi = 0; vi < 4; ++vi) for (std::size_t m = 0; m < kFaults.size(); ++m)
        {
            const Fault& fl = kFaults[m];
            if ((pl == 0 and vi == 3) or (fl.kind == 'P' and sh == 0) or (fl.kind == 'X' and vi != 2)) continue;
            if (dump and (vi != 2 or m != 0 or pl != 0)) continue;
            if (dd and (vi != 2 or m != 0)) continue;
            if (nbm and (pl != 0 or id >= 20)) continue;
            if ((solid or cylm) and pl != 0) continue;
            if (job++ % nsh != shard) continue;
            const int oid = dump ? 2000 : id;   // the check run is not one of the 20
            Obj o = cylm ? draw_cyl(oid, mvc == "bottle") : draw_obj(oid, sh == 1, pl == 0, solid); std::vector<Look> Ls;
            std::vector<NbTruth> nbt; if (nbm) { nbt = add_neighbours(o, id); for (const auto& q : nbt) o.nbx.push_back(q.box); }
            for (std::size_t k = 0; k < kViews[vi].deg.size(); ++k)
                Ls.push_back(make_look(o, oid, pl, vi, int(k), kViews[vi].deg[k], fl.kind == 'X' ? (k == 4 ? kFaults[2] : kFaults[0]) : fl));
            const std::string pre = std::format("{},{},{},{},{}", sh ? "sofa" : "solid", pl ? "free" : "wall", kViews[vi].name, fl.name, id);
            const auto put = [&](int k, const char* e, const Est& x) { f << pre << ',' << k << ',' << e << ',' << csv(x) << '\n'; };
            put(-1, "truth", {o.w, o.d, o.c.x(), o.c.y(), o.H, o.yaw});
            put(0, "reference", reference(Ls));
            if (not cylm) { BoxFilter B(o.yaw); int k = 0; for (const auto& L : Ls) { B.add(look_sides(L, o.sofa, o.yaw), T[std::size_t(sh)]); put(k++, "box", B.est()); } }
            for (const bool li : {true, false})
            {
                if ((nbm or solid or cylm) and not li) continue;
                const long p0 = out.n_pose, o0 = out.n_odo, s0 = out.n_sensor;
                if (dd)
                {
                    const std::string nm = std::format("syn_{}{:02d}_{}", nbm ? "nb" : solid ? "fridge" : cylm ? (mvc == "bottle" ? "bottle" : "cyl") : pl ? "free" : "wall", id, li ? "live" : "cam");
                    g_dump_as = (fs::path(dd) / (nm + ".bin")).string();
                    if (cylm)   // STEM cx cy H r z0 (H the cylinder's top above the floor)
                    { std::ofstream t(fs::path(dd) / "truth.txt", std::ios::app); t.imbue(std::locale::classic()); t << std::format("{} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f}\n", nm, o.c.x(), o.c.y(), o.H, o.cyl[0].r, o.cyl[0].z0); }
                    else std::ofstream(fs::path(dd) / "truth.txt", std::ios::app) << std::format("{} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f} {:.6f}\n", nm, o.c.x(), o.c.y(), o.H, o.w, o.d, o.yaw);
                    if (nbm) write_nb_files(fs::path(dd), nm, man / "nightstand.concept.toml", nbt, id);
                    if (nbm and id == 10 and std::getenv("MV_NB_PNG")) write_png(std::getenv("MV_NB_PNG"), o, Ls[0].tru);
                }
                const auto r = run_engine(Ls, o.c, 240 / int(Ls.size()), cfg, li, key({44, std::uint64_t(oid), std::uint64_t(pl), std::uint64_t(vi)}));
                if (out.n_pose == p0 or out.n_odo == o0 or out.n_sensor == s0) { std::print(stderr, "the graph lookups were not replaced\n"); return 3; }
                const char* e = li ? "engine" : "engine_cam"; put(-1, li ? "birth" : "birth_cam", r.birth);
                for (std::size_t q = 0; q < r.after_look.size(); ++q) put(int(q), e, r.after_look[q]);
            }
            f.flush();
        }
    }
    return 0;
}
#endif
