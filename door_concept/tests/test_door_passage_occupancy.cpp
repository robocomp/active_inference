// test_door_passage_occupancy.cpp — owner rulings 2026-12-14 (tourDY door_25: a fridge standing on a door born from one frame).
// The scene is test_door_object_confusion's: a 10 x 10 m room, the door in the top wall (y = 5), the ZED 1280 x 720, f = 700, 1.2 m up.
//   (F) THE COVER IS A POSTERIOR EXPECTATION, NOT A PER-CYCLE STEP. A claim whose box edge sits on a sightline: with the claim's pose
//       posterior (sd sigma) the share it hides is the Gaussian mass of the offsets that put it on that sightline, so a 1 mm jitter of the
//       published pose moves o by at most phi_max * 2 mm / sigma (phi_max = 1/sqrt(2 pi), the Gaussian density's peak; s is 1-Lipschitz
//       in a translation of the box). The step model moves a whole column of the aperture lattice instead, and L with it.
//   (M) A CLAIM WHOSE TRANSFORM DID NOT RESOLVE THIS CYCLE IS STILL A CLAIM. The node is in the snapshot (the object was not deleted),
//       only its pose failed to resolve: the last resolved claim stands. A node gone from the snapshot, or a new room frame, drops it.
//   (P) PASSAGE OCCUPANCY. A door's passage (the aperture's width along the wall, the leaf's reach w across it on both faces, floor to
//       lintel) must be clear of solids: a claimed solid there has P = p_o of standing in it, and under D that happens only if the door
//       is blocked by it, with the class's probability eps (owner 2026-12-14: 0.02 immovable panel fronts, 1 movable things). Under N
//       nothing constrains it. l_occ = ln[(1 - p_o) + p_o eps], a place-level term in the prior.
//       (P1) door_25: a fridge on a place born from one frame falls below the delete line;
//       (P2) a chair standing in a real doorway leaves it as it is (eps = 1: the term is exactly 0);
//       (P3) a real door beside a fridge, its passage clear: the term is 0 with an exact pose, and small with a pose posterior.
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

struct Run { float L = 0.f, passage = 0.f; std::vector<float> Ls, o; };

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
    out.passage = pb.prior.passage;
    return out;
}

int main()
{
    rc::DoorConfig cfg;
    cfg.exist_object_confusion = true;   // the live config (etc/config.toml)
    cfg.exist_passage_eps_immovable = 0.02f;   // the owner ruling 2026-12-14 (etc/config.toml Existence.PassageEpsImmovable)
    cfg.exist_passage_eps_movable = 1.0f;
    const float del_line = decide(0.0f, Role::Ordinary, CostEstimator::logged_default().costs(cfg.exist_max_room_s)).delete_line;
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

    // ── (P) passage occupancy ──
    const std::vector<Vec2f> views{stand(3.0f, 0.0f, 1.0f), stand(3.0f, -25.0f, 1.0f), stand(3.0f, 25.0f, 1.0f)};
    {   // (P1) door_25: a 0.9 m place born from ONE frame with a door mask, the fridge (0.60 x 0.60 x 1.90, P 0.98, sd 6 cm) standing on it,
        //      then six views, close ones included, through which the fridge hides the place
        const rc::DoorFitState th = door_at(0.9f, cfg.door_prior_h_m, 0.10f);
        const rc::exclusion::Claim fridge = box("refrigerator_26", 1.0f - 0.10f, 5.0f - 0.30f, 0.60f, 0.60f, 1.90f, 0.98f, 0.06f);
        std::vector<Step> plan{{views[0], {}, true}};
        const std::vector<Vec2f> six{stand(3.0f, 0.0f, 1.0f), stand(2.0f, -20.0f, 1.0f), stand(2.0f, 20.0f, 1.0f),
                                     stand(1.5f, 0.0f, 1.0f), stand(1.2f, 10.0f, 1.0f), stand(2.5f, -30.0f, 1.0f)};
        for (const auto& v : six) for (int k = 0; k < 10; ++k) plan.push_back({v, {fridge}, true});
        rc::DoorConfig off = cfg; off.exist_passage_eps_immovable = 1.0f;   // the term off: today's model
        const Run on = run(cfg, th, plan), today = run(off, th, plan);
        std::print("(P1) door_25: passage {:+.3f} | L with the term {:+.3f}, without {:+.3f} | delete line {:+.3f}\n",
                   on.passage, on.L, today.L, del_line);
        CHECK(today.L > del_line);   // the red: occlusion holds and nothing speaks against the door
        CHECK(on.L < del_line);
    }
    {   // (P2) a chair (0.5 x 0.5 x 0.9 m) standing in a real 0.85 m doorway, 0.4 m out from the wall: a movable thing, eps = 1
        const rc::DoorFitState th = door_at(0.85f, cfg.door_prior_h_m, 0.05f);
        const rc::exclusion::Claim chair = box("chair_3", 1.0f, 5.0f - 0.40f - 0.25f, 0.5f, 0.5f, 0.9f, 0.98f, 0.06f);
        std::vector<Step> plan;
        for (const auto& v : views) for (int k = 0; k < 10; ++k) plan.push_back({v, {chair}, true});
        const Run r = run(cfg, th, plan);
        std::print("(P2) chair in a doorway: passage {:+.6f} | L {:+.3f}\n", r.passage, r.L);
        CHECK(r.passage == 0.0f);
        CHECK(r.L > del_line and r.L > 0.0f);
    }
    {   // (P3) a real 0.85 m door, the fridge against the wall 5 cm beyond its jamb: the passage is clear
        rc::DoorFitState th = door_at(0.85f, cfg.door_prior_h_m, 0.0f);   // exact poses
        rc::DoorFitState th_s = door_at(0.85f, cfg.door_prior_h_m, 0.05f);
        const float fx = 1.0f + 0.425f + 0.05f + 0.30f;
        std::vector<Step> exact, smear, none;
        for (const auto& v : views)
            for (int k = 0; k < 10; ++k)
            {
                exact.push_back({v, {box("refrigerator_26", fx, 5.0f - 0.30f, 0.60f, 0.60f, 1.90f, 0.98f, 0.0f)}, true});
                smear.push_back({v, {box("refrigerator_26", fx, 5.0f - 0.30f, 0.60f, 0.60f, 1.90f, 0.98f, 0.02f)}, true});
                none.push_back({v, {}, true});
            }
        rc::DoorConfig off = cfg; off.exist_passage_eps_immovable = 1.0f;
        const Run e = run(cfg, th, exact), e_off = run(off, th, exact), sm = run(cfg, th_s, smear);
        std::print("(P3) door beside a fridge: passage exact {:+.6f} (L {:+.4f}, without the term {:+.4f}) | place sd 5 cm + fridge sd 2 cm {:+.4f} (L {:+.3f})\n",
                   e.passage, e.L, e_off.L, sm.passage, sm.L);
        CHECK(e.passage == 0.0f and e.L == e_off.L);
        CHECK(sm.passage <= 0.0f and sm.L > 0.0f);
    }
    std::print("{}\n", fails == 0 ? "ALL PASS" : std::format("{} FAILURE(S)", fails));
    return fails == 0 ? 0 : 1;
}
