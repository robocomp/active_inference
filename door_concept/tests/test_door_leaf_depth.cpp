// test_door_leaf_depth.cpp — the LEAF-DEPTH existence channel (frame_depth_model.h, view_ledger.h DepthAgg, existence_update.cpp).
//
// door_22 (tourY_p1, 2026-12-12): a door hypothesis on the kitchen fridge lived a whole visit at p 0.72. No channel asked whether the
// place is a HOLE in the wall. This test renders synthetic ZED depth for the scene of test_door_core_existence (a door in the top wall
// y = 4.99 of a 10 x 10 m room, ZED 1280 x 720, f = 700, 1.2 m up) and checks the channel's model-level claims:
//   (m) the per-sample log ratio: a flat wall refutes a door, and refutes a door believed OPEN harder; a leaf recessed in the reveal or
//       a hole confirms; an object standing in front of the wall plane refutes;
//   (s) frame_depth_steps on rendered depth reads those three geometries with the right sign;
//   (l) the ledger aggregate is two-sided and survives serialise / parse (and a string without it still parses);
//   (o) observe_place: a phantom on a blank wall and a look-alike standing proud of it LOSE perceptual evidence, a real recessed door and
//       an open one GAIN it, and occlusion HOLDS (a non-door mask over the place: no term at all).
// Env DOOR_LEAF_DEPTH_OFF=1 runs (o) with no depth frame (the agent before the channel): the phantom cases then fail (red first).
// Built by tests/CMakeLists.txt (door_core_lib). Run from door_concept/.
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <print>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "core/existence_update.h"
#include "core/frame_depth_model.h"
#include "core/view_ledger.h"

using namespace rc::door::core;

static int failures = 0;
static void check(bool ok, const std::string& what)
{
    std::println("  [{}] {}", ok ? "PASS" : "FAIL", what);
    if (not ok) ++failures;
}

constexpr float kWallY = 4.99f;
constexpr int kW = 1280, kH = 720;
constexpr float kF = 700.f;
const std::vector<Vec2f> kRoom{{-5.f, -5.f}, {5.f, -5.f}, {5.f, 5.f}, {-5.f, 5.f}};

static Mat4d body_pose(const Vec2f& at, const Vec2f& target)
{
    const Vec2f d = (target - at).normalized();
    const double th = std::atan2(d.y(), d.x()) - std::numbers::pi / 2.0;
    Mat4d T = Mat4d::Identity();
    T(0, 0) = std::cos(th); T(0, 1) = -std::sin(th);
    T(1, 0) = std::sin(th); T(1, 1) = std::cos(th);
    T(0, 3) = at.x(); T(1, 3) = at.y();
    return T;
}
static Mat4d lift(double z) { Mat4d T = Mat4d::Identity(); T(2, 3) = z; return T; }
static CameraIntrinsics zed_cam()
{
    CameraIntrinsics c; c.present = true; c.width = kW; c.height = kH; c.focal_x = kF; c.focal_y = kF; return c;
}

// What stands at the place: nothing (a blank wall), a shut leaf recessed in the reveal, an open hole, or an object in front of the wall.
enum class Scene { Wall, ShutRecessed, OpenHole, ProudObject, NarrowObject };
struct Hole { float x0, x1, h; };

// The ZED depth (camera-forward metres, CV_32F) of the room seen from room_T_zed: the wall y = kWallY, the floor and a 2.7 m ceiling;
// inside the hole the leaf plane / the room beyond; the object's front face kProud in front of the wall over the hole's extent.
static cv::Mat render(const Mat4d& room_T_zed, Scene sc, const Hole& hole)
{
    constexpr double kRecess = 0.09, kBeyond = 3.0, kProud = 0.55, kObjH = 1.8;
    cv::Mat d(kH, kW, CV_32F, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    const Eigen::Matrix3d R = room_T_zed.topLeftCorner<3, 3>();
    const Eigen::Vector3d O = room_T_zed.block<3, 1>(0, 3);
    for (int r = 0; r < kH; ++r)
        for (int c = 0; c < kW; ++c)
        {
            const Eigen::Vector3d dc((c - kW / 2) / double(kF), 1.0, -(r - kH / 2) / double(kF));   // camera frame, forward = 1
            const Eigen::Vector3d dr = R * dc;
            double best = std::numeric_limits<double>::infinity();
            const auto plane_y = [&](double y, auto inside)
            {
                if (std::abs(dr.y()) < 1e-9) return;
                const double t = (y - O.y()) / dr.y();
                if (not (t > 0.0)) return;
                const Eigen::Vector3d P = O + t * dr;
                if (inside(P)) best = std::min(best, t);
            };
            const auto in_hole = [&](const Eigen::Vector3d& P) { return P.x() >= hole.x0 and P.x() <= hole.x1 and P.z() >= 0.0 and P.z() <= hole.h; };
            plane_y(kWallY, [&](const Eigen::Vector3d& P) { return P.z() >= 0.0 and P.z() <= 2.7 and not (sc != Scene::Wall and sc != Scene::ProudObject and in_hole(P)); });
            if (sc == Scene::ShutRecessed) plane_y(kWallY + kRecess, in_hole);
            if (sc == Scene::OpenHole) plane_y(kWallY + kBeyond, [&](const Eigen::Vector3d& P) { return P.z() >= 0.0 and P.z() <= 2.7; });
            if (sc == Scene::ProudObject)
                plane_y(kWallY - kProud, [&](const Eigen::Vector3d& P) { return P.x() >= hole.x0 and P.x() <= hole.x1 and P.z() >= 0.0 and P.z() <= kObjH; });
            if (sc == Scene::NarrowObject)
            {   // a 0.6 x 0.6 x 1.8 m box against the wall, centred on the place (narrower and lower than the door: a cabinet, a fridge)
                const double cx = 0.5 * (hole.x0 + hole.x1);
                plane_y(kWallY - 0.6, [&](const Eigen::Vector3d& P) { return std::abs(P.x() - cx) <= 0.3 and P.z() >= 0.0 and P.z() <= 1.8; });
                for (const double sx : {cx - 0.3, cx + 0.3})
                    if (std::abs(dr.x()) > 1e-9)
                        if (const double t = (sx - O.x()) / dr.x(); t > 0.0)
                        {
                            const Eigen::Vector3d P = O + t * dr;
                            if (P.y() >= kWallY - 0.6 and P.y() <= kWallY and P.z() >= 0.0 and P.z() <= 1.8) best = std::min(best, t);
                        }
            }
            for (const double z : {0.0, 2.7})
                if (std::abs(dr.z()) > 1e-9)
                    if (const double t = (z - O.z()) / dr.z(); t > 0.0)
                    {
                        const Eigen::Vector3d P = O + t * dr;
                        if (P.y() <= kWallY) best = std::min(best, t);
                    }
            if (std::isfinite(best)) d.at<float>(r, c) = static_cast<float>(best);   // dc.y = 1: t IS the forward depth
        }
    return d;
}

static Vec2f stand(float range, float deg)
{
    const float a = deg * std::numbers::pi_v<float> / 180.0f;
    return {1.0f + range * std::sin(a), kWallY - range * std::cos(a)};
}

int main()
{
    std::setlocale(LC_ALL, "");
    const bool depth_off = std::getenv("DOOR_LEAF_DEPTH_OFF") != nullptr;

    std::println("(m) the per-sample log ratio");
    check(frame_depth_llr(0.0f, 0.0f) < 0.0f, "a flat wall (x = 0) refutes a shut door");
    check(frame_depth_llr(0.0f, 1.0f) < frame_depth_llr(0.0f, 0.0f), "...and refutes a door believed OPEN harder (it predicts a hole)");
    check(frame_depth_llr(0.09f, 0.0f) > 0.0f, "a leaf recessed in the reveal (x = +0.09) confirms a shut door");
    check(frame_depth_llr(2.0f, 1.0f) > 0.0f, "a hole 2 m deep confirms an open door");
    check(frame_depth_llr(-0.5f, 0.0f) < 0.0f and frame_depth_llr(-0.5f, 1.0f) < 0.0f, "an object 0.5 m in front of the wall refutes, shut or open");
    {
        bool finite = true;
        for (float x = -12.0f; x <= 12.0f; x += 0.01f)
            for (const float p : {0.0f, 0.5f, 1.0f}) finite = finite and std::isfinite(frame_depth_llr(x, p));
        check(finite, "the log ratio is finite for every step and every P(open) (no empty bin)");
    }

    const rc::DoorConfig cfg0;
    const rc::DoorFitState door = typical_door_at({1.0f, kWallY}, 0.85f, cfg0.door_prior_h_m, kRoom);
    const Vec2f a = door.aperture.wall_O + door.aperture.s * door.aperture.wall_u, bpt = a + door.aperture.w * door.aperture.wall_u;
    const Hole hole{std::min(a.x(), bpt.x()), std::max(a.x(), bpt.x()), door.aperture.h};
    const CameraIntrinsics cam = zed_cam();

    std::println("(s) frame_depth_steps on rendered depth");
    {
        const Vec2f at = stand(3.0f, 15.0f);
        const Mat4d rtz = body_pose(at, {1.0f, kWallY}) * lift(1.2);
        const Mat4d zrt = rtz.inverse();
        const rc::edges::PointProjector project = [&](const Eigen::Vector3d& P) -> std::optional<rc::edges::ProjectedVertex>
        {
            const Eigen::Vector4d Pc = zrt * P.homogeneous();
            if (Pc.y() <= 0.2) return std::nullopt;
            rc::edges::ProjectedVertex v;
            v.px = cv::Point2f(float(kW / 2 + kF * Pc.x() / Pc.y()), float(kH / 2 - kF * Pc.z() / Pc.y()));
            v.depth_m = float(Pc.y());
            return v;
        };
        const auto probe = rc::door::build_frame_probe(door.aperture, project, nullptr, nullptr, kW, kH, cfg0.frame_casing_m, cfg0.exist_boundary_sigma_m);
        const auto median = [&](Scene s)   // the weighted MEAN step of the frame
        {
            const auto st = rc::door::frame_depth_steps(probe, render(rtz, s, hole));
            double sx = 0.0, sw = 0.0;
            for (const auto& q : st) { sx += double(q.w) * q.x; sw += q.w; }
            return sw > 0.0 ? float(sx / sw) : std::numeric_limits<float>::quiet_NaN();
        };
        const float mw = median(Scene::Wall), ms = median(Scene::ShutRecessed), mo = median(Scene::OpenHole), mp = median(Scene::ProudObject);
        std::println("    mean step: wall {:+.3f}  recessed leaf {:+.3f}  open hole {:+.3f}  object in front {:+.3f}", mw, ms, mo, mp);
        check(std::abs(mw) < std::abs(ms) and std::abs(mw) < std::abs(mp), "the blank wall reads the smallest step");
        check(ms > 0.0f and mo > ms, "a recessed leaf reads behind the wall face, an open hole further behind");
        check(mp < 0.0f, "an object in front of the wall reads NEARER on the hole side");
    }

    std::println("(l) the ledger aggregate");
    {
        ViewLedger L;
        const auto v = L.observe({1.0f, 2.0f}, {1.0f, kWallY}, {0.0f, -1.0f}, 1.0f, 0.0f, 0);
        L.add_frame_depth(v, -1.5f, 0.8f);
        L.add_frame_depth(v, -0.5f, 0.4f);
        L.recompute(v, false);
        const float expect = float((0.8 * -1.5 + 0.4 * -0.5) / 2.0);
        check(std::abs(L.perceptual_sum() - expect) < 1e-5f, std::format("two-sided: the view's term is the mean weighted frame term ({:+.3f})", L.perceptual_sum()));
        const auto s = L.serialise();
        const auto P = ViewLedger::parse(s, false);
        check(P.has_value() and std::abs(P->perceptual_sum() - L.perceptual_sum()) < 1e-5f, "serialise / parse keeps the leaf-depth term (" + s.substr(s.find("FD")) + ")");
        ViewLedger E;
        (void)E.observe({1.0f, 2.0f}, {1.0f, kWallY}, {0.0f, -1.0f}, 1.0f, 0.0f, 0);
        const auto se = E.serialise();
        check(se.find("FD") == std::string::npos and ViewLedger::parse(se, false).has_value(), "a ledger with no leaf-depth term writes and reads as before");
        check(not ViewLedger::parse(s + " 1", false).has_value(), "trailing garbage after the block is still rejected");
    }

    std::println("(o) observe_place{}", depth_off ? "  [DOOR_LEAF_DEPTH_OFF: no depth frame]" : "");
    DetectorTable det = default_detectors();
    const auto run = [&](Scene sc, bool occluded) -> std::pair<double, int>
    {
        rc::DoorConfig cfg;
        MaskPacket pkt; pkt.valid = true;
        if (occluded)
        {   // a non-door mask (a chair in front of the place) over the whole image
            MaskSlice s; s.label = "chair"; s.pixel_begin = 0;
            for (int r = 0; r < kH; r += 3) for (int c = 0; c < kW; c += 3) pkt.mask_pixels.emplace_back(float(c), float(r));
            s.pixel_end = pkt.mask_pixels.size();
            pkt.slices.push_back(s);
        }
        std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> doors;
        PlaceBelief b;
        int terms = 0;
        for (const float deg : {-30.0f, 0.0f, 30.0f})
            for (int k = 0; k < 3; ++k)
            {
                const Vec2f at = stand(3.0f + 0.05f * k, deg);
                const Mat4d rtz = body_pose(at, {1.0f, kWallY}) * lift(1.2);
                const cv::Mat depth = render(rtz, sc, hole);
                const ExistenceScene scene{cfg, rtz, cam, pkt, kRoom, rc::door::RoomBand{cfg.exist_wall_thickness_m, cfg.exist_boundary_sigma_m}, doors};
                ExistenceFrame fr{scene, cfg, det};
                fr.zed_spec = camera_spec(cam);
                if (not depth_off) fr.depth = &depth;
                const auto t = observe_place(b, door, fr, 0, 0.0f, nullptr);
                if (std::isfinite(t.fd_dl)) ++terms;
            }
        return {b.Sc(), terms};
    };
    const auto [s_wall, n_wall] = run(Scene::Wall, false);
    const auto [s_shut, n_shut] = run(Scene::ShutRecessed, false);
    const auto [s_open, n_open] = run(Scene::OpenHole, false);
    const auto [s_proud, n_proud] = run(Scene::ProudObject, false);
    const auto [s_occ, n_occ] = run(Scene::Wall, true);
    const auto [s_narrow, n_narrow] = run(Scene::NarrowObject, false);
    std::println("    Sc after 3 views x 3 frames: blank wall {:+.2f} ({} terms)  recessed shut door {:+.2f}  open hole {:+.2f}  object in front {:+.2f}  occluded wall {:+.2f} ({} terms)",
                 s_wall, n_wall, s_shut, s_open, s_proud, s_occ, n_occ);
    check(s_wall < 0.0, "a phantom on a blank wall loses perceptual evidence");
    check(s_proud < 0.0, "a look-alike standing in front of the wall loses perceptual evidence");
    std::println("    a 0.6 m box standing against the wall at the place: Sc {:+.2f} ({} terms)", s_narrow, n_narrow);
    check(s_narrow < 0.0, "a look-alike narrower and lower than the door (a cabinet, a fridge) loses perceptual evidence");
    check(s_shut > 0.0, "a real door with its leaf in the reveal gains it");
    check(s_open > 0.0, "an open doorway gains it");
    check(n_occ == 0 and s_occ == 0.0, "occlusion HOLDS: a non-door mask over the place makes no trial at all");

    std::println("{}", failures == 0 ? "ALL PASS" : std::format("{} FAILED", failures));
    return failures == 0 ? 0 : 1;
}
