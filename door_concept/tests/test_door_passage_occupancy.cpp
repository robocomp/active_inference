// test_door_passage_occupancy.cpp — owner rulings 2026-12-14 (tourDY door_25: a fridge standing on a door born from one frame).
// The scene is test_door_object_confusion's: a 10 x 10 m room, the door in the top wall (y = 5), the ZED 1280 x 720, f = 700, 1.2 m up.
//   (F) THE COVER IS A POSTERIOR EXPECTATION, NOT A PER-CYCLE STEP. A claim whose box edge sits on a sightline: with the claim's pose
//       posterior (sd sigma) the share it hides is the Gaussian mass of the offsets that put it on that sightline, so a 1 mm jitter of the
//       published pose moves o by at most phi_max * 2 mm / sigma (phi_max = 1/sqrt(2 pi), the Gaussian density's peak; s is 1-Lipschitz
//       in a translation of the box). The step model moves a whole column of the aperture lattice instead, and L with it.
//   (M) A CLAIM WHOSE TRANSFORM DID NOT RESOLVE THIS CYCLE IS STILL A CLAIM. The node is in the snapshot (the object was not deleted),
//       only its pose failed to resolve: the last resolved claim stands. A node gone from the snapshot, or a new room frame, drops it.
#include <cmath>
#include <numbers>
#include <print>
#include <string>
#include <vector>
#include "../src/core/existence_update.h"
#include "../src/core/object_confusion.h"
#include "../src/core/claim_memory.h"
#include "../src/core/door_decision.h"

using namespace rc::door::core;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { ++fails; std::print("FAIL {}:{}: {}\n", __FILE__, __LINE__, #c); } } while (0)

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
static CameraIntrinsics zed_cam() { CameraIntrinsics c; c.present = true; c.width = kW; c.height = kH; c.focal_x = kF; c.focal_y = kF; return c; }
static Vec2f stand(float range, float deg, float door_x)
{
    const float a = deg * std::numbers::pi_v<float> / 180.0f;
    return {door_x + range * std::sin(a), kWallY - range * std::cos(a)};
}
// A floor-standing object: footprint centre, extents along x / y, height; its existence and an isotropic position sd.
static rc::exclusion::Claim box(std::string name, float cx, float cy, float wx, float wy, float H, float p = 1.0f, float sd = 0.0f)
{
    rc::exclusion::Claim c{std::move(name), 1, {cx, cy, wx, wy, 0.0f}, 0.0f, H};
    c.p_exists = p;
    c.cov_xx = c.cov_yy = sd * sd;
    return c;
}

// A door place at x = 1 in the top wall, the localisation chain's along-wall sd `sd` (DoorFitState::chain_cov_xx)
static rc::DoorFitState door_at(float w, float h, float sd)
{
    rc::DoorFitState th = typical_door_at({1.0f, kWallY}, w, h, kRoom);
    th.chain_cov_xx = sd * sd;
    return th;
}

struct Run { float L = 0.f; std::vector<float> Ls, o; };

// One frame per entry of `plan`: (standpoint, the claims that cycle, a door hit or not). One visit per standpoint change.
struct Step { Vec2f at; std::vector<rc::exclusion::Claim> objects; bool hit = true; };
static Run run(const rc::DoorConfig& cfg, const rc::DoorFitState& th, const std::vector<Step>& plan)
{
    MaskPacket pkt; pkt.valid = true;
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> doors;
    const DetectorTable det = default_detectors();
    const CameraIntrinsics cam = zed_cam();
    const Vec2f door_xy = th.aperture.centre_xy();
    Run out;
    PlaceBelief pb;
    int visit = 0;
    for (std::size_t i = 0; i < plan.size(); ++i)
    {
        if (i > 0 and (plan[i].at - plan[i - 1].at).norm() > 0.0f) ++visit;
        const Mat4d body = body_pose(plan[i].at, door_xy);
        const std::optional<Mat4d> rtz = body * lift(1.2);
        const ExistenceScene scene{cfg, rtz, cam, pkt, kRoom, rc::door::RoomBand{cfg.exist_wall_thickness_m, cfg.exist_boundary_sigma_m}, doors};
        ExistenceFrame fr{scene, cfg, det};
        fr.zed_ran = true; fr.zed_spec = camera_spec(cam);
        std::vector<FrameDetection> dets;
        if (plan[i].hit) dets.push_back({door_xy, -1.0f, 0});
        fr.dets = dets;
        fr.objects = plan[i].objects;
        const auto t = observe_place(pb, th, fr, visit, 0.0f, nullptr);
        out.o.push_back(t.cover_o);
        out.Ls.push_back(pb.L());
    }
    out.L = pb.L();
    return out;
}

int main()
{
    rc::DoorConfig cfg;
    cfg.exist_object_confusion = true;   // the live config (etc/config.toml)
    const double phi_max = 1.0 / std::sqrt(2.0 * std::numbers::pi);

    // ── (F) the cover on its boundary: a fridge whose edge sits on a sightline, published 1 mm either side of it on alternate cycles ──
    {
        const rc::DoorFitState th = door_at(0.9f, cfg.door_prior_h_m, 0.0f);
        const Vec2f at = stand(3.0f, 0.0f, 1.0f);
        const Eigen::Vector3d cam = (body_pose(at, th.aperture.centre_xy()) * lift(1.2)).block<3, 1>(0, 3);
        const auto fridge_at = [&](float cx, float sd) { return box("refrigerator_26", cx, 5.0f - 0.30f, 0.60f, 0.60f, 1.90f, 1.0f, sd); };
        const auto hard_o = [&](float cx) { const std::vector<rc::exclusion::Claim> v{fridge_at(cx, 0.0f)}; return object_cover(cam, th.aperture, v).hidden; };
        float lo = 1.0f + 0.2f, hi = 1.0f + 0.3f;   // the fridge's left edge between 0.9 and 1.0 m: inside the aperture's right half
        const float o_lo = hard_o(lo);
        for (int k = 0; k < 40; ++k) { const float m = 0.5f * (lo + hi); (hard_o(m) == o_lo ? lo : hi) = m; }
        const float edge = 0.5f * (lo + hi), dx = 0.001f, sd = 0.05f;
        // the flicker: the largest gap, frame by frame, between the run published at edge - 1 mm and the one at edge + 1 mm
        const auto flicker = [&](float s_) {
            std::vector<Step> a, b;
            for (int k = 0; k < 20; ++k) { a.push_back({at, {fridge_at(edge - dx, s_)}, true}); b.push_back({at, {fridge_at(edge + dx, s_)}, true}); }
            const Run ra = run(cfg, th, a), rb = run(cfg, th, b);
            float dL = 0.f, d_o = 0.f;
            for (std::size_t i = 0; i < ra.Ls.size(); ++i) { dL = std::max(dL, std::abs(ra.Ls[i] - rb.Ls[i])); d_o = std::max(d_o, std::abs(ra.o[i] - rb.o[i])); }
            return std::pair{d_o, dL};
        };
        const auto [do_h, dL_h] = flicker(0.0f);
        const auto [do_s, dL_s] = flicker(sd);
        const double bound = phi_max * 2.0 * dx / sd;
        std::print("(F) edge at cx {:.4f}, +-1 mm | step model (exact pose): |do| {:.4f} |dL| {:.4f} | posterior (sd {:.2f} m): |do| {:.5f} "
                   "(bound phi_max 2dx/sd = {:.5f}) |dL| {:.5f}\n", edge, do_h, dL_h, sd, do_s, bound, dL_s);
        CHECK(do_h > 0.0f);                 // the step model flips a sample
        CHECK(do_s <= bound + 1e-6);
        CHECK(dL_s < 0.1f * dL_h);
    }

    // ── (M) the claim memory ──
    {
        ObjectInfo f;
        f.id = 26; f.name = "refrigerator_26"; f.type = "object"; f.width_m = 0.6f; f.depth_m = 0.6f; f.height_m = 1.9f;
        Mat4d T = Mat4d::Identity(); T(0, 3) = -3.88; T(1, 3) = -0.83;
        f.room_T_node = T;
        ClaimMemory mem;
        const auto c1 = mem.update({f}, "room_1");
        ObjectInfo g = f; g.room_T_node.reset();   // the transform did not resolve this cycle
        const auto c2 = mem.update({g}, "room_1");
        const int held2 = mem.held();
        ObjectInfo h = f; h.width_m.reset();       // the footprint attribute is missing this cycle
        const auto c3 = mem.update({h}, "room_1");
        const auto c4 = mem.update({}, "room_1");  // the node is gone
        const auto c5 = mem.update({g}, "room_1");
        const auto c6 = mem.update({f}, "room_1");
        const auto c7 = mem.update({g}, "room_2"); // another room frame: the old pose means nothing there
        std::print("(M) claims: resolved {} | unresolved {} (held {}) | no footprint {} | gone {} | back unresolved {} | resolved {} | new room {}\n",
                   c1.size(), c2.size(), held2, c3.size(), c4.size(), c5.size(), c6.size(), c7.size());
        CHECK(c1.size() == 1 and c2.size() == 1 and held2 == 1 and c3.size() == 1);
        CHECK(c2.size() == 1 and c2[0].fp.cx == c1[0].fp.cx and c2[0].fp.cy == c1[0].fp.cy);
        CHECK(c4.empty() and c5.empty() and c6.size() == 1 and c7.empty());
    }

    std::print("{}\n", fails == 0 ? "ALL PASS" : std::format("{} FAILURE(S)", fails));
    return fails == 0 ? 0 : 1;
}
