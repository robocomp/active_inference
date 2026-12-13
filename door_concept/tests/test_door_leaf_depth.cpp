// test_door_leaf_depth.cpp — the LEAF-DEPTH existence channel (frame_depth_model.h, view_ledger.h DepthAgg, existence_update.cpp).
//
// door_22 (tourY_p1, 2026-12-12): a door hypothesis on the kitchen fridge lived a whole visit at p 0.72. No channel asked whether the
// place is a HOLE in the wall. This test renders synthetic ZED depth for the scene of test_door_core_existence (a door in the top wall
// y = 4.99 of a 10 x 10 m room, ZED 1280 x 720, f = 700, 1.2 m up) and checks the channel's model-level claims:
//   (m) the frame term (frame_depth_frame_term, review I2): a recessed leaf, a proud casing and a hole confirm a door; a flush door is NOT
//       refuted (its term shrinks toward 0 as the frame grows: depth cannot tell it from wall); an object in front of the wall refutes the
//       door and confirms a look-alike; a read under a mask is depth-aware (a nearer read is explained by the occluder, a wall read is not);
//       P(open) aged over the leaf's change hazard;
//   (s) frame_depth_steps on rendered depth reads those geometries with the right sign;
//   (l) the ledger aggregate (door and look-alike terms) is two-sided and survives serialise / parse (FD and FD2; none still parses);
//   (o) observe_place: a phantom on a blank wall and a look-alike standing proud of it LOSE perceptual evidence, a real recessed door and
//       an open one GAIN it, a flush door is not refuted harder than the wall it looks like, and a ZED mask is depth-aware (review I3):
//       a mask over a blank wall still reads the wall, a mask over an object in front of the wall leaves it a look-alike (Sk > Sc).
// Env DOOR_LEAF_DEPTH_OFF=1 runs (o) with no depth frame (the agent before the channel): the phantom cases then fail (red first).
// (Before the 2026-12-12 rebuild, red: the flush door, the proud casing and both masked cases failed under the two-face histogram.)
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
enum class Scene { Wall, ShutRecessed, ShutFlush, OpenHole, ProudObject, NarrowObject };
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
            if (sc == Scene::ShutFlush) plane_y(kWallY + 0.005, in_hole);   // a flush leaf: 5 mm behind the face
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

    std::println("(m) the frame term");
    const rc::DoorConfig cfgm;
    const float W = cfgm.exist_wall_thickness_m, C = cfgm.frame_casing_m, E = 0.85f;
    const auto frame = [&](float x, int n, float rho = 0.0f, float leaf_front = 0.0f)
    {
        std::vector<rc::door::DepthStep> st;
        for (int i = 0; i < n; ++i)   // reads about x, jittered within the measured noise core (whose mean is the wall's own offset μ)
            st.push_back({x + float(fitted::kFrameDepthNoiseMu) + 0.002f * float((i % 5) - 2), 1.0f, 3.0f, leaf_front, rho, {}});
        return st;
    };
    const auto T = [&](float x, int n, float po, float rho = 0.0f) { return frame_depth_frame_term(frame(x, n, rho), po, W, C, E); };
    check(T(0.09f, 40, 0.0f).l > 0.0, "a leaf recessed in the reveal (x = +0.09) confirms a shut door");
    check(T(-0.03f, 40, 0.0f).l > 0.0, "a casing standing 3 cm proud (x = -0.03) confirms a shut door (review I2: the casing is in the prior)");
    check(T(2.0f, 40, 1.0f).l > 0.0, "a hole 2 m deep confirms an open door");
    check(T(0.0f, 40, 1.0f).l < T(0.0f, 40, 0.0f).l, "a flat read refutes a door believed OPEN harder than a shut one (it predicts a hole)");
    {
        const double t50 = T(0.0f, 50, 0.0f).l * 50.0, t400 = T(0.0f, 400, 0.0f).l * 400.0;
        std::println("    a flush door (x = 0): frame total {:+.3f} at 50 samples, {:+.3f} at 400 (the old histogram: about -2.75 per sample)", t50, t400);
        check(t400 > 8.0 * t50 and t400 > t50 - 1.5 * std::log(8.0),
              "a FLUSH door is not refuted per sample: 8x the samples moves its frame total by at most the Laplace ln of the posterior width (~ln n)");
    }
    {
        const auto tp = T(-0.5f, 40, 0.0f), to = T(-0.5f, 40, 1.0f);
        std::println("    object 0.5 m in front: T_D shut {:+.3f} open {:+.3f}  T_K {:+.3f} (per sample)", tp.l, to.l, tp.lk);
        check(tp.l < tp.lk and to.l < tp.lk and tp.lk > 0.5,
              "an object 0.5 m in front of the wall is NOT a door's read (shut or open, T_D stays near 0 or below) and IS a look-alike's (T_K)");
        const auto tm = T(-0.5f, 40, 0.0f, 0.5f), tw = T(0.0f, 40, 0.0f, 0.5f), tw0 = T(0.0f, 40, 0.0f);
        check(tm.lk > 0.0 and tm.lk < tp.lk, "under a mask the nearer read is partly the occluder's: still a look-alike, by less");
        check(tw.l <= 0.0 and std::abs(tw.l - tw0.l) <= std::abs(tw0.l) + 1e-9, "under a mask a WALL read still reads wall (depth-aware: not a hold)");
    }
    {
        bool finite = true;
        for (float x = -12.0f; x <= 12.0f; x += 0.05f)
            for (const float p : {0.0f, 0.5f, 1.0f})
            {
                const auto t = T(x, 3, p, 0.5f);
                finite = finite and std::isfinite(t.l) and std::isfinite(t.lk);
            }
        check(finite, "the terms are finite for every step and every P(open)");
        const auto lf = frame_depth_frame_term(frame(-0.4f, 40, 0.0f, 1.0f), 1.0f, W, C, E);
        check(lf.l > T(-0.4f, 40, 1.0f).l, "the door's OWN leaf swung toward the camera explains a nearer read on the open branch");
    }
    {
        const double h = 1.0 / 600.0, pm = 2.0944;
        const double fresh = leaf_p_open_aged(0.02, 1.0, h, pm), old = leaf_p_open_aged(0.02, 86400.0, h, pm), none = leaf_p_open_aged(0.02, std::nan(""), h, pm);
        std::println("    P(open) of a leaf seen shut (0.02): 1 s later {:.3f}, a day later {:.3f}", fresh, old);
        check(std::abs(fresh - 0.02) < 1e-3 and std::abs(old - (1.0 - std::sin(pm) / pm)) < 1e-6 and none == 0.02,
              "P(open) is marginal over the leaf's change hazard: fresh = the posterior, old = a moved leaf's open share, unknown age = as is");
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
        L.add_frame_depth(v, -1.5f, 0.8f, 0.7f);
        L.add_frame_depth(v, -0.5f, 0.4f, 0.2f);
        L.recompute(v, false);
        const float expect = float((0.8 * -1.5 + 0.4 * -0.5) / 2.0), expect_k = float((0.8 * 0.7 + 0.4 * 0.2) / 2.0);
        check(std::abs(L.perceptual_sum() - expect) < 1e-5f, std::format("two-sided: the view's term is the mean weighted frame term ({:+.3f})", L.perceptual_sum()));
        check(std::abs(L.lookalike_sum() - expect_k) < 1e-5, std::format("under a look-alike the view carries T_K instead ({:+.3f})", L.lookalike_sum()));
        const auto s = L.serialise();
        const auto P = ViewLedger::parse(s, false);
        check(P.has_value() and std::abs(P->perceptual_sum() - L.perceptual_sum()) < 1e-5f and std::abs(P->lookalike_sum() - L.lookalike_sum()) < 1e-5,
              "serialise / parse keeps both leaf-depth terms (" + s.substr(s.find("FD")) + ")");
        std::string old = s.substr(0, s.find(" FD2")) + " FD 1 1 -0.7";
        const auto O = ViewLedger::parse(old, false);
        check(O.has_value() and std::abs(O->lookalike_sum() - O->perceptual_sum()) < 1e-6, "an FD block written before the look-alike term parses (T_K = the door's)");
        ViewLedger E;
        (void)E.observe({1.0f, 2.0f}, {1.0f, kWallY}, {0.0f, -1.0f}, 1.0f, 0.0f, 0);
        const auto se = E.serialise();
        check(se.find("FD") == std::string::npos and ViewLedger::parse(se, false).has_value(), "a ledger with no leaf-depth term writes and reads as before");
        check(not ViewLedger::parse(s + " 1", false).has_value(), "trailing garbage after the block is still rejected");
    }

    std::println("(o) observe_place{}", depth_off ? "  [DOOR_LEAF_DEPTH_OFF: no depth frame]" : "");
    DetectorTable det = default_detectors();
    struct Run { double sc = 0.0, sk = 0.0; int terms = 0; };
    const auto run = [&](Scene sc, bool occluded, const char* label = "chair") -> Run
    {
        rc::DoorConfig cfg;
        MaskPacket pkt; pkt.valid = true;
        if (occluded)
        {   // a non-door mask over the whole image (a chair in front of the place; or the look-alike itself, detected as what it is)
            MaskSlice s; s.label = label; s.pixel_begin = 0;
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
        return {b.Sc(), b.Sk(), terms};
    };
    const Run wall = run(Scene::Wall, false), shut = run(Scene::ShutRecessed, false), open = run(Scene::OpenHole, false);
    const Run proud = run(Scene::ProudObject, false), narrow = run(Scene::NarrowObject, true, "refrigerator"), flush = run(Scene::ShutFlush, false);
    const Run narrow_bare = run(Scene::NarrowObject, false);
    const Run occ = run(Scene::Wall, true), occ_proud = run(Scene::ProudObject, true);
    std::println("    Sc after 3 views x 3 frames: blank wall {:+.2f} ({} terms)  recessed shut door {:+.2f}  flush shut door {:+.2f}  open hole {:+.2f}",
                 wall.sc, wall.terms, shut.sc, flush.sc, open.sc);
    std::println("    object in front {:+.2f} (Sk {:+.2f})  0.6 m masked box {:+.2f} (Sk {:+.2f})  masked wall {:+.2f} ({} terms)  masked object in front {:+.2f} (Sk {:+.2f})",
                 proud.sc, proud.sk, narrow.sc, narrow.sk, occ.sc, occ.terms, occ_proud.sc, occ_proud.sk);
    check(wall.sc < 0.0, "a phantom on a blank wall loses perceptual evidence");
    check(proud.sc < 0.0 and proud.sk > proud.sc, "a look-alike standing in front of the wall loses perceptual evidence, and depth says look-alike (Sk > Sc)");
    std::println("    the same box with NO mask (an object the detector does not name): Sc {:+.2f} (Sk {:+.2f})", narrow_bare.sc, narrow_bare.sk);
    check(narrow.sk > narrow.sc and narrow.sc < shut.sc, "a fridge-sized box (masked as what it is) reads as a look-alike (Sk > Sc), far below a real door");
    check(shut.sc > 0.0, "a real door with its leaf in the reveal gains it");
    check(open.sc > 0.0, "an open doorway gains it");
    check(flush.sc >= wall.sc - 1e-6 and flush.sc > proud.sc, "a FLUSH door is refuted no harder than the blank wall it looks like in depth");
    check(occ.terms > 0 and occ.sc < 0.0, "a ZED mask over a blank wall does not hide the wall's depth (review I3: no hold on a wall read)");
    check(occ_proud.sk > occ_proud.sc, "a masked object in front of the wall: the nearer read is the occluder's, and it stays a look-alike (Sk > Sc)");

    std::println("{}", failures == 0 ? "ALL PASS" : std::format("{} FAILED", failures));
    return failures == 0 ? 0 : 1;
}
