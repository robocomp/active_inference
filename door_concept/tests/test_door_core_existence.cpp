// test_door_core_existence.cpp — Task 8 of the door-existence model: DoorCore::update_existence on ONE belief per door place
// (prior + carried + crossing + view ledger, costed decision). Rewritten; no case of the old file survives except the
// determinism and classic-locale checks and the ImageSource tape check. The scene is the old one: a door in the top wall
// (y = 5) of a 10 x 10 m room, the ZED 1280 x 720, f = 700, 1.2 m up, the ricoh (equirect 3840 x 1920) 1.0 m up.
//
// Core-level cases drive DoorCore::step with a TrackerWorld whose door is born through the tracker from one ZED detection
// (birth by comparison: one good hit view). Helper-level cases drive existence_update.h's observe_place directly, where a
// case needs views from separate visits (the ledger never merges views of different visits) or a camera the core input
// cannot stage simply (the ricoh with known strips).
//
// Build + run (from door_concept/):
//   g++ -std=c++23 -O1 -I/usr/include/eigen3 -I/usr/include/opencv4 tests/test_door_core_existence.cpp \
//       src/core/door_core.cpp src/core/door_fit.cpp src/core/door_existence.cpp src/core/existence_update.cpp \
//       src/core/door_visibility.cpp src/core/door_cycle_io.cpp src/door_belief.cpp src/door_model.cpp \
//       src/door_frame_evidence.cpp ../common/contour_edge/contour_edge_check.cpp ../common/contour_edge/contour_edge_project.cpp \
//       ../common/contour_edge/contour_depth_check.cpp -lzstd -lopencv_core -lopencv_imgproc \
//       -o /tmp/test_door_core_existence && /tmp/test_door_core_existence
#include <array>
#include <fstream>
#include <clocale>
#include <filesystem>
#include <cmath>
#include <numbers>
#include <tuple>
#include <print>
#include <string>
#include <unordered_map>
#include <vector>
#include <opencv2/imgproc.hpp>
#include <unordered_set>
#include <optional>
#include <span>
#include <set>
#include <map>
#include <functional>
#include <memory>
#define private public   // the order test reads other_p_on_wall and the last-cycle p maps directly
#include "../src/core/door_core.h"
#undef private
#include "../src/core/door_existence.h"
#include "../src/core/existence_update.h"
#include "../src/door_opening_edges.h"
#include "../src/door_leaf_channel.h"
#include "../src/door_leaf_birth.h"
#include "../src/core/bernoulli_filter.h"
#include "../../common/contour_edge/contour_edge_check.h"

using namespace rc::door::core;
using K = rc::door::DoorDecisionKind;

#ifndef AGENT_DIR
#define AGENT_DIR "."
#endif
static int fails = 0;
#define CHECK(c) do { if (not (c)) { ++fails; std::print("FAIL {}:{}: {}\n", __FILE__, __LINE__, #c); } } while (0)

struct ExistWorld final : TrackerWorld
{
    DoorCore* core = nullptr;
    rc::DoorConfig cfg;
    std::uint64_t room = 7;
    std::vector<Vec2f> polygon{{-5.f, -5.f}, {5.f, -5.f}, {5.f, 5.f}, {-5.f, 5.f}};
    mutable std::unordered_map<std::uint64_t, rc::DoorFitState> st;
    std::uint64_t next_id = 1000;
    std::vector<std::string> events;

    std::uint64_t room_id() const override { return room; }
    std::vector<Vec2f> room_polygon() const override { return polygon; }
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> fit_states() const override
    {
        std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> v;
        for (auto& [id, s] : st) v.emplace_back(id, &s);
        std::ranges::sort(v, {}, &std::pair<std::uint64_t, rc::DoorFitState*>::first);   // a deterministic order
        return v;
    }
    std::optional<IdentityMatch> match_identity(const Vec2f&) const override { return std::nullopt; }
    void retire(std::uint64_t id) override { st.erase(id); }
    void set_assigned_mask(std::uint64_t id, int slice) override
    { if (auto it = st.find(id); it != st.end()) it->second.assigned_mask_idx = slice; }
    void after_association(const TrackerCycleInfo&) override {}
    std::uint64_t create_door(const BirthRequest&) override
    {
        const std::uint64_t id = next_id++;
        rc::DoorState s;
        s.w = cfg.door_prior_w_m; s.h = cfg.door_prior_h_m; s.thickness = cfg.door_thickness_m;
        rc::DoorFitState f;
        core->fit().init_instance(f, id, "door_" + std::to_string(id - 999), s);
        st.emplace(id, std::move(f));
        return id;
    }
    std::optional<std::string> adopt_birth(std::uint64_t id, int slice, const Vec3f&) override
    {
        const auto it = st.find(id);
        if (it == st.end()) return std::nullopt;
        it->second.assigned_mask_idx = slice;
        return it->second.node_name;
    }
    std::vector<std::uint64_t> fit_targets() override
    {
        std::vector<std::uint64_t> v;
        for (const auto& [id, s] : st) v.push_back(id);
        std::ranges::sort(v);
        return v;
    }
    rc::DoorFitState* begin_fit(std::uint64_t id) override
    { const auto it = st.find(id); return it == st.end() ? nullptr : &it->second; }
    void before_remove(std::uint64_t id) override { events.push_back("before " + std::to_string(id)); }
    void remove_door(std::uint64_t id, float) override { events.push_back("remove " + std::to_string(id)); st.erase(id); }
};

constexpr float kWallY = 4.99f;
constexpr int kW = 1280, kH = 720;
constexpr float kF = 700.f;
const std::vector<Vec2f> kRoom{{-5.f, -5.f}, {5.f, -5.f}, {5.f, 5.f}, {-5.f, 5.f}};

// The body at `at`, yawed so the ZED's forward (+y of the camera frame) points at `target`.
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
static CameraIntrinsics ricoh_cam()
{
    CameraIntrinsics c; c.present = true; c.width = 3840; c.height = 1920; c.projection_model = 1; return c;
}

struct DoorDet { float x = 1.0f, y = kWallY, w = 1.0f, conf = 0.9f, trunc = 0.0f; };
// A leaf seen side-on: a door-high mask whose plan view is the segment a -> b (Task 9, spec §3.6).
struct LeafDet { Vec2f a, b; float conf = 0.9f; };

// One cycle: the robot at `at` looking at `target`, these ZED door detections (an empty list = a frame with no door mask: a
// small plant in the corner, so the packet is a real frame).
static DoorCycleInput input(std::uint64_t cycle, int frame, const Vec2f& at, const Vec2f& target, const std::vector<DoorDet>& dets,
                            double hz = 10.0, std::optional<Mat6d> cov = std::nullopt, const std::vector<LeafDet>& leaves = {},
                            const std::optional<BpearlSweep>& sweep = std::nullopt)
{
    DoorCycleInput in;
    in.cycle = cycle;
    in.t_steady_ns = static_cast<std::int64_t>(static_cast<double>(cycle) * 1e9 / hz);
    in.t_wall_ms = 1'700'000'000'000 + static_cast<std::int64_t>(static_cast<double>(cycle) * 1000.0 / hz);
    in.robot.present = true;
    in.robot.room_T_body = body_pose(at, target);
    in.robot.body_T_zed = lift(1.2);
    in.robot.rt_cov = cov;
    in.camera = zed_cam();
    RoomInfo r; r.id = 7; r.name = "room_7"; in.rooms.rooms.push_back(r);
    MaskPacket p;
    p.valid = true;
    p.frame_id = frame;
    p.timestamp_ms = 1000 + static_cast<std::uint64_t>(frame);
    const Mat4d zed_T_room = (*in.robot.room_T_body * lift(1.2)).inverse();
    for (const auto& d : dets)
    {
        MaskSlice s;
        s.support_begin = p.support_points.size();
        for (int i = 0; i <= 20; ++i)
            for (int j = 0; j <= 21; ++j)
            {
                const float jitter = 0.004f * static_cast<float>(((i * 7 + j * 13) % 5) - 2);
                p.support_points.emplace_back(d.x - 0.5f * d.w + d.w * static_cast<float>(i) / 20.0f, d.y + jitter, 0.1f * static_cast<float>(j));
            }
        s.support_end = p.support_points.size();
        s.label = "door"; s.class_id = 1000.f; s.confidence = d.conf;
        s.centroid = {d.x, d.y, 1.05f}; s.bbox_min = {d.x - 0.5f * d.w, d.y - 0.01f, 0.0f}; s.bbox_max = {d.x + 0.5f * d.w, d.y + 0.01f, 2.1f};
        s.trunc_frac = d.trunc; s.range = (Vec2f(d.x, d.y) - at).norm(); s.centroid_radius = 0.1f; s.source = 0; s.has_depth = true;
        // the mask's pixels: the projected box (a pinhole, the cycle's pose)
        float c0 = 1e9f, c1 = -1e9f, r0 = 1e9f, r1 = -1e9f;
        for (const float xx : {d.x - 0.5f * d.w, d.x + 0.5f * d.w})
            for (const float zz : {0.0f, 2.1f})
            {
                const Eigen::Vector4d P = zed_T_room * Eigen::Vector4d(xx, d.y, zz, 1.0);
                if (P.y() <= 0.2) continue;
                const Eigen::Vector2d uv = camera_project(in.camera, P.head<3>());
                c0 = std::min(c0, float(uv.x())); c1 = std::max(c1, float(uv.x())); r0 = std::min(r0, float(uv.y())); r1 = std::max(r1, float(uv.y()));
            }
        s.pixel_begin = p.mask_pixels.size();
        for (float r = std::max(0.f, r0); r < std::min(float(kH), r1); r += 3.0f)
            for (float c = std::max(0.f, c0); c < std::min(float(kW), c1); c += 3.0f) p.mask_pixels.emplace_back(c, r);
        s.pixel_end = p.mask_pixels.size();
        p.slices.push_back(s);
    }
    for (const auto& lf : leaves)
    {
        MaskSlice s;
        s.support_begin = p.support_points.size();
        for (int i = 0; i <= 20; ++i)
            for (int j = 0; j <= 21; ++j)
            {
                const Vec2f q = lf.a + (lf.b - lf.a) * (static_cast<float>(i) / 20.0f);
                const float jitter = 0.004f * static_cast<float>(((i * 7 + j * 13) % 5) - 2);
                p.support_points.emplace_back(q.x() + jitter, q.y(), 0.1f * static_cast<float>(j));
            }
        s.support_end = p.support_points.size();
        const Vec2f mid = 0.5f * (lf.a + lf.b);
        s.label = "door"; s.class_id = 1000.f; s.confidence = lf.conf;
        s.centroid = {mid.x(), mid.y(), 1.05f};
        s.bbox_min = {std::min(lf.a.x(), lf.b.x()), std::min(lf.a.y(), lf.b.y()), 0.0f}; s.bbox_max = {std::max(lf.a.x(), lf.b.x()), std::max(lf.a.y(), lf.b.y()), 2.1f};
        s.trunc_frac = 0.0f; s.range = (mid - at).norm(); s.centroid_radius = 0.1f; s.source = 0; s.has_depth = true;
        float c0 = 1e9f, c1 = -1e9f, r0 = 1e9f, r1 = -1e9f;
        for (const Vec2f& e : {lf.a, lf.b})
            for (const float zz : {0.0f, 2.1f})
            {
                const Eigen::Vector4d P = zed_T_room * Eigen::Vector4d(e.x(), e.y(), zz, 1.0);
                if (P.y() <= 0.2) continue;
                const Eigen::Vector2d uv = camera_project(in.camera, P.head<3>());
                c0 = std::min(c0, float(uv.x())); c1 = std::max(c1, float(uv.x())); r0 = std::min(r0, float(uv.y())); r1 = std::max(r1, float(uv.y()));
            }
        s.pixel_begin = p.mask_pixels.size();
        for (float r = std::max(0.f, r0); r < std::min(float(kH), r1); r += 3.0f)
            for (float c = std::max(0.f, c0); c < std::min(float(kW), c1); c += 3.0f) p.mask_pixels.emplace_back(c, r);
        s.pixel_end = p.mask_pixels.size();
        p.slices.push_back(s);
    }
    {
        MaskSlice s;
        s.label = "plant"; s.class_id = 5.f; s.confidence = 0.8f; s.source = 0; s.has_depth = true;
        s.pixel_begin = p.mask_pixels.size();
        for (int r = 0; r < 30; r += 3) for (int c = 0; c < 30; c += 3) p.mask_pixels.emplace_back(c, r);
        s.pixel_end = p.mask_pixels.size();
        p.slices.push_back(s);
    }
    in.masks = std::move(p);
    in.bpearl = sweep;
    return in;
}

struct Rig
{
    DoorCoreConfig cfg;
    ExistWorld w;
    DoorCore core;
    std::vector<rc::door::DoorDecision> removes, births;
    // These cases jump between standpoints from one cycle to the next: a teleport is not a turn, so turning is priced only where a case asks.
    static DoorCoreConfig config(bool turns, bool one_model = false, bool one_currency = false, bool confusion = false) { DoorCoreConfig c; if (not turns) c.door.ai2_ang_lever_m = 0.0f; c.door.exist_one_model = one_model; c.door.exist_one_currency = one_currency; c.door.exist_object_confusion = confusion; return c; }
    std::vector<std::string> csv, cost_rows;
    std::uint64_t cycle = 0;
    int frame = 0;
    explicit Rig(bool turns = false, bool one_model = false, bool one_currency = false, bool confusion = false) : cfg(config(turns, one_model, one_currency, confusion)), core(cfg)
    {
        w.cfg = cfg.door;
        w.core = &core;
        // These cases exercise the decision's mechanics at C_keep = C_delete (the delete line is exactly L = 0, `default_costs()`); the
        // agent never runs on equal costs (CostEstimator::logged_default() is the core's own default) - cases that need the real
        // line set costs themselves.
        core.set_costs(CostEstimator{});
        core.connect(&w, {.decision = [this](const rc::door::DoorDecision& d)
                          {
                              if (d.kind == static_cast<std::uint16_t>(K::Remove)) { removes.push_back(d); w.events.push_back("REMOVE"); }
                              if (d.kind == static_cast<std::uint16_t>(K::Birth)) births.push_back(d);
                          },
                          .diag = [this](const DiagRow& d)
                          {
                              if (d.stream == "door_existence_log.csv") csv.push_back(d.line);
                              if (d.stream == "door_cost_events.csv") cost_rows.push_back(d.line);
                          }});
    }
    DoorCycleOutput step(DoorCycleInput in) { return core.step(std::move(in)); }
    DoorCycleOutput look(const Vec2f& at, const Vec2f& target, const std::vector<DoorDet>& dets = {}, double hz = 10.0,
                         std::optional<Mat6d> cov = std::nullopt)
    { ++cycle; ++frame; return step(input(cycle, frame, at, target, dets, hz, cov)); }
    rc::DoorFitState* door() { return w.st.empty() ? nullptr : &w.st.begin()->second; }
    /// One cycle looking AWAY from the door (nothing observed): the newborn's prior is replaced by its fitted size's.
    void settle(const Vec2f& at) { look(at, {at.x(), at.y() - 5.0f}); }
};

// The standpoint at `range` from the door (1, 5) along bearing `deg` from its inward normal (−y).
static Vec2f stand(float range, float deg, float door_x = 1.0f)
{
    const float a = deg * std::numbers::pi_v<float> / 180.0f;
    return {door_x + range * std::sin(a), kWallY - range * std::cos(a)};
}
static const Vec2f kDoor{1.0f, kWallY + 0.01f};

// ── helper level: one place, frames composed by hand ──────────────────────────────────────────────────────────────────
struct Bench
{
    rc::DoorConfig cfg;
    MaskPacket pkt;
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> doors;
    DetectorTable det = default_detectors();
    Bench() { pkt.valid = true; }
    ExistenceTrace frame(PlaceBelief& b, const rc::DoorFitState& th, const Vec2f& at, const Vec2f& target, bool zed, bool ricoh,
                         std::vector<FrameDetection> dets, int visit, std::optional<Mat6d> cov = std::nullopt,
                         std::optional<LidarOpening> lidar = std::nullopt)
    {
        const Mat4d body = body_pose(at, target);
        const std::optional<Mat4d> room_T_zed = body * lift(1.2);
        const CameraIntrinsics cam = zed_cam(), ric = ricoh_cam();
        const ExistenceScene scene{cfg, room_T_zed, cam, pkt, kRoom, rc::door::RoomBand{cfg.exist_wall_thickness_m, cfg.exist_boundary_sigma_m}, doors};
        ExistenceFrame fr{scene, cfg, det};
        fr.zed_ran = zed; fr.zed_spec = camera_spec(cam);
        if (ricoh) { fr.ricoh_ran = true; fr.ricoh_spec = camera_spec(ric); fr.room_T_ricoh = body * lift(1.0); }
        fr.rt_cov = cov;
        fr.dets = dets;
        return observe_place(b, th, fr, visit, 0.0f, nullptr, -1, 0.0f, std::nullopt, lidar);
    }
};
static rc::DoorFitState shut_door(float width = 0.85f) { return typical_door_at({1.0f, kWallY}, width, rc::DoorConfig{}.door_prior_h_m, kRoom); }
static SizePrior fit_size_prior() { const rc::DoorConfig c; return {c.door_prior_w_m, c.door_prior_w_std, c.door_prior_h_m, c.door_prior_h_std}; }
static Costs default_costs() { return CostEstimator{}.costs(rc::DoorConfig{}.exist_max_room_s); }

int main()
{
    if (std::setlocale(LC_ALL, "es_ES.UTF-8") == nullptr) std::setlocale(LC_ALL, "");
    const Vec2f A0 = stand(4.0f, 0.0f);

    // ── birth_by_comparison (spec test 8): 0.80 / 1.00 m candidates born after one good hit view ────────────────────────
    for (const float w : {0.80f, 1.00f})
    {
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, w}});
        std::print("birth_by_comparison: {:.2f} m candidate after one hit view -> {} birth(s), L={:.3f}\n", w, r.births.size(),
                   r.door() ? r.door()->belief.L() : NAN);
        CHECK(r.births.size() == 1);
        CHECK(r.door() != nullptr and r.door()->belief.L() > 0.0f);
    }
    // ── one_model_base_rate (Task 3 fix round 1): the per-wall rate reads the OTHER doors' previous-cycle p, never a door's own former candidate
    {
        const float first = std::log(0.4f / 0.6f), another = std::log(0.01f / 0.99f);
        Rig r(false, true);
        r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.births.size() == 1);
        for (int k = 0; k < 3; ++k)
        {
            r.settle(A0);
            CHECK(r.door() != nullptr);
            if (r.door() == nullptr) break;
            std::print("one_model alone, settle {}: base_rate {:.4f} (first {:.4f})\n", k, r.door()->belief.prior.base_rate, first);
            CHECK(std::abs(r.door()->belief.prior.base_rate - first) < 1e-4f);
        }
        // a door and a pending candidate on one wall, each charged by the wall's JOINT count posterior (final review 1: nothing depends on which was born first, so a
        // door that holds its place against a second place must carry the evidence for it: six hit views from six bearings; the second place has three).
        // Each one's rate is strictly between the two seed rates.
        Rig q(false, true);
        for (int k = 0; k < 6; ++k) q.look(stand(4.0f, 15.0f * static_cast<float>(k) - 35.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        for (int k = 0; k < 3; ++k) q.look(stand(4.0f, 0.0f, 3.0f), {3.0f, kWallY + 0.01f}, {{3.0f, kWallY, 0.9f}});
        std::print("one_model door + candidate: {} doors, {} candidates\n", q.w.st.size(), q.core.candidates().size());
        CHECK(q.w.st.size() == 1 and q.core.candidates().size() == 1);
        if (q.w.st.size() == 1 and q.core.candidates().size() == 1)
        {
            const auto& d = q.w.st.begin()->second;
            const auto& c = q.core.candidates().front();
            std::print("  door p={:.3f} base_rate {:.4f} | candidate p={:.3f} base_rate {:.4f}\n", d.belief.p(), d.belief.prior.base_rate, c.belief.p(), c.belief.prior.base_rate);
            CHECK(d.belief.prior.base_rate < first and d.belief.prior.base_rate > another);
            CHECK(c.belief.prior.base_rate < first and c.belief.prior.base_rate > another);
        }
    }
    // ── wall_seeds_are_not_refused_by_each_other (final review 1): four wall seeds on one 4 m wall, 30 steps with no mask. The wall's count
    //    posterior shares the wall's probability among them (diluted, not refuted): every seed stays an OPEN question, and no p oscillates
    //    (the previous-cycle charge refused all four at L = -1.8..-2.2 and swung period-2 at k >= 3).
    {
        Rig r(false, true);
        r.core.set_costs(CostEstimator::logged_default());
        r.settle(A0);
        const std::string room = r.core.room_name();
        for (const float x : {-1.5f, -0.5f, 0.5f, 1.5f}) CHECK(r.core.hypothesise_place(room, Vec2f(x, kWallY), true));
        std::vector<std::vector<float>> p(4);
        for (int k = 0; k < 30; ++k)
        {
            r.settle(A0);
            for (std::size_t i = 0; i < r.core.candidates().size() and i < 4; ++i) p[i].push_back(r.core.candidates()[i].belief.p());
        }
        CHECK(r.core.candidates().size() == 4);
        float swing = 0.0f;
        for (std::size_t i = 0; i < r.core.candidates().size(); ++i)
        {
            const auto& c = r.core.candidates()[i];
            std::print("seed {}: p={:.3f} L={:+.2f} base_rate {:+.3f} base_open {:+.3f} open {}\n", i, c.belief.p(), c.belief.L(), c.belief.prior.base_rate, c.base_open, r.core.candidate_is_open(c));
            CHECK(r.core.candidate_is_open(c));
            for (std::size_t k = 6; k + 1 < p[i].size(); ++k) swing = std::max(swing, std::abs(p[i][k + 1] - p[i][k]));
        }
        std::print("four seeds, 30 steps: largest p change after step 6: {:.2e}\n", swing);
        CHECK(swing < 1e-4f);
    }
    // ── the_blob_pays_its_measured_width (2026-11-09, clean19-21): the measurement is scored against the prior, not the measurement after
    //    that prior has pulled it (0.36 m pulled to 0.95 m paid -0.20 nats; five phantoms measuring 0.23-0.41 m were born on it)
    {
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, 0.36f}});
        std::print("narrow blob: 0.36 m candidate after one hit view -> {} birth(s), size term {:.2f}\n", r.births.size(),
                   r.core.candidates().empty() ? NAN : r.core.candidates().front().belief.prior.size);
        CHECK(r.births.empty());
        CHECK(not r.core.candidates().empty() and r.core.candidates().front().belief.prior.size < -3.0f);
    }
    // ── a_later_view_measures_the_width_again: one narrow glimpse must not hold a real door back; the size term is this frame's, as the band's
    {
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, 0.36f}});
        CHECK(r.births.empty());
        r.look(A0, kDoor, {{1.0f, kWallY, 1.00f}});
        std::print("narrow then full: {} birth(s)\n", r.births.size());
        CHECK(r.births.size() == 1);
    }
    // ── a_borderline_mask_is_not_a_door (2026-11-09, clean19-21: real doors were born from masks of 0.53-0.83, 11 of 14 phantoms below 0.53)
    {
        const ConfidenceModel m = default_detectors().confidence;
        CHECK(confidence_reliability(0.47f, m) < 0.2f);
        CHECK(confidence_reliability(0.75f, m) > 0.9f);
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, 1.0f, 0.47f}});
        std::print("borderline mask: conf 0.47 -> {} birth(s)\n", r.births.size());
        CHECK(r.births.empty());
    }
    // ── a_rotating_frame_says_little: the same confident mask, from a camera turning at about 2.5 rad/s, then at rest
    {
        const Vec2f aside = kDoor + Vec2f(1.0f, 0.0f);
        Rig still(true), turning(true);
        still.look(A0, kDoor);
        still.look(A0, kDoor, {{}});
        turning.look(A0, aside);
        turning.look(A0, kDoor, {{}});
        std::print("rotation: still -> {} birth(s), turning -> {} birth(s)\n", still.births.size(), turning.births.size());
        CHECK(still.births.size() == 1);
        CHECK(turning.births.empty());
        CHECK(rotation_reliability(0.0f, 2.0f, 0.6f) == 1.0f);
        CHECK(rotation_reliability(0.5f, 2.0f, 0.6f) < 0.3f);
    }
    {   // a 3 m candidate (size term −45 nats): vision saturates at −ln(lambda) (spec §3.1b), so no number of views creates it — only a physical test could (separate passes: views of different visits never merge)
        Bench b;
        const rc::DoorFitState th = typical_door_at({1.0f, kWallY}, 3.0f, rc::DoorConfig{}.door_prior_h_m, kRoom);
        PlaceBelief pb;
        pb.prior = prior_of(th, kRoom, false, {0.2f, 0.1f}, 0, b.cfg.tracker_detection_noise_m, 0.0f, true, fit_size_prior(), 0.0f);
        int n = 0;
        bool born_after_one = false, born = false;
        while (not born and n < 200)
        {
            ++n;
            b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, n);
            born = decide(pb.L(), Role::Ordinary, default_costs()).exists;
            if (n == 1) born_after_one = born;
        }
        std::print("birth_by_comparison: 3 m candidate (size term {:.2f}) born after {} hit views\n", pb.prior.size, n);
        CHECK(not born_after_one);
        CHECK(not born and n == 200);                                        // 200 hit views: the saturation holds it under the size prior (it was born after enough with the old unbounded sum)
        // Re-derived (owner 12-13, view-rate model): D and K see the same likelihood ℓ(y) of the rate multiplier y = ln v (view_ledger.h
        // rate_sums) under different priors, so vision ≤ −ln λ + (Sc − Sk) and Sc − Sk = ln E_K[p_D/p_K | data], ŷ the data's first best y
        // (a scan of the views' summed view_bern_llr): p_D(y) = φ(y/σ_s)/σ_s, p_K(y) = e^{y+σ_s²/2}(1 − Φ((y+σ_s²)/σ_s)). Off, the ratio is 1.
        const double sg = kDoorRateScaleSigma;
        const auto ell = [&](double y)
        {
            double t = 0.0;
            for (const auto& v : pb.ledger.views())
                if (const auto& a = v.bern[0]; a.n > 0) t += view_bern_llr(a.n, a.sum_q / a.n, a.sum_f / a.n, a.sum_hit_w, std::exp(y));
            return t;
        };
        const auto g = [&](double y)   // ln p_D(y) − ln p_K(y)
        {
            return -0.5 * (y / sg) * (y / sg) - std::log(sg * std::sqrt(2.0 * std::numbers::pi))
                   - (y + 0.5 * sg * sg + std::log(0.5 * std::erfc((y + sg * sg) / (sg * std::numbers::sqrt2))));
        };
        const auto lpk = [&](double y) { return y + 0.5 * sg * sg + std::log(0.5 * std::erfc((y + sg * sg) / (sg * std::numbers::sqrt2))); };
        double yhat = 0.0, best = -1e300;
        for (double y = -3.0; y <= 3.0; y += 0.001) if (const double t = ell(y); t > best + 1e-9) { best = t; yhat = y; }
        // Every frame here hits: the door's rate saturates (r = min(u·μ, 1), view_bern_llr), so ℓ is FLAT for y ≥ ŷ and below it falls by
        // tens of nats per unit (200 views). Then E_K[p_D/p_K | data] = P_D(y > ŷ) / P_K(y > ŷ), with P_D(y > ŷ) = 1 − Φ(ŷ/σ_s) and, for the
        // ex-Gaussian x − t, P_K(y > ŷ) = P_D(y > ŷ) − p_K(ŷ). (Were ℓ peaked instead, the gap would be g(ŷ), the Laplace limit.)
        const bool flat_above = std::abs(ell(yhat + 0.5) - best) < 1e-6;
        const double TD = 0.5 * std::erfc(yhat / (sg * std::numbers::sqrt2)), pK = std::exp(lpk(yhat));
        const double gap = not b.cfg.exist_view_rate_model ? 0.0 : flat_above ? std::log(TD / (TD - pK)) : g(yhat);
        const double bound = pb.prior.total() - std::log(lookalike_lambda(pb.lookalike, pb.prior.base_rate)) + gap;
        std::print("    L {:+.3f}; Sc−Sk {:+.3f}, derived gap at ŷ {:+.3f} (rate saturated above: {}) {:+.3f}; bound {:+.3f}\n", pb.L(), pb.Sc() - pb.Sk(), yhat, flat_above, gap, bound);
        CHECK(pb.L() < bound + 0.05f);
    }
    {   // off any wall: a door detection in the middle of the room is never born, however long it is seen
        Rig r;
        for (int k = 0; k < 300; ++k)
            r.look(stand(4.0f, static_cast<float>(k % 7) * 20.0f - 60.0f), {1.0f, 0.5f}, {{1.0f, 0.5f, 0.9f}});
        std::print("birth_by_comparison: off-wall candidate after 300 frames -> {} birth(s)\n", r.births.size());
        CHECK(r.births.empty());
    }
    {   // a second door on the same wall needs more views, and is still born under strong evidence
        Rig r;
        r.look(stand(4.0f, 0.0f, -2.0f), {-2.0f, kWallY}, {{-2.0f, kWallY, 0.9f}});
        CHECK(r.births.size() == 1);
        const Vec2f d2{2.5f, kWallY};
        r.look(stand(4.0f, 0.0f, 2.5f), d2, {{2.5f, kWallY, 0.9f}});
        const bool after_one = r.births.size() == 2;
        int views = 1;
        for (const float deg : {-45.0f, 45.0f, -70.0f, 70.0f})
        {
            if (r.births.size() == 2) break;
            ++views;
            r.look(stand(3.0f, deg, 2.5f), d2, {{2.5f, kWallY, 0.9f}});
        }
        std::print("birth_by_comparison: second door on the wall born after {} views (not after one: {})\n", views, not after_one);
        CHECK(not after_one);
        CHECK(r.births.size() == 2);   // vision saturates near ln(0.01/0.002) = +1.6 for a further door: enough to be born (Pablo 2026-11-08, spec §3.1b)
    }

    // ── unseen_door_unchanged (spec test 2): behind the camera, around a wall, overflowing the ZED at 0.5 m — both cameras ─
    {
        Rig r;
        // an L-shaped room: the lower-right quadrant is cut away, so a robot in the lower-left leg cannot see the top wall's right
        r.w.polygon = {{-5.f, -5.f}, {0.f, -5.f}, {0.f, 2.f}, {5.f, 2.f}, {5.f, 5.f}, {-5.f, 5.f}};
        const Vec2f door{3.0f, kWallY};
        r.look({3.0f, 2.5f}, door, {{3.0f, kWallY, 0.9f}});
        CHECK(r.births.size() == 1);
        r.settle({3.0f, 2.5f});
        const float L0 = r.door() ? r.door()->belief.L() : NAN;
        const std::size_t v0 = r.door() ? r.door()->belief.ledger.views().size() : 0;
        const auto with_ricoh = [&](DoorCycleInput in, float win_from, float win_to)
        {
            in.ricoh = ricoh_cam();
            in.robot.body_T_ricoh = lift(1.0);
            if (win_to > win_from) in.masks->ricoh_windows = {Vec2f(win_from, win_to)};   // the ricoh's processed strip
            return in;
        };
        const float pi = std::numbers::pi_v<float>;
        const auto phase = [&](const char* what, const Vec2f& at, const Vec2f& tgt, float wf, float wt)
        {
            for (int k = 0; k < 600; ++k)
            { ++r.cycle; ++r.frame; r.step(with_ricoh(input(r.cycle, r.frame, at, tgt, {}), wf, wt)); }
            std::print("unseen_door_unchanged: after 1 min {}: L {:.6f}, {} views; last row {}", what, r.door() ? r.door()->belief.L() : NAN,
                       r.door() ? r.door()->belief.ledger.views().size() : 0, r.csv.empty() ? std::string("\n") : r.csv.back());
        };
        phase("behind the camera", {3.0f, 2.5f}, {3.0f, -5.0f}, -0.75f * pi, -0.25f * pi);   // the ricoh's strip looks away too
        phase("around a wall", {-2.0f, -4.0f}, door, 0.0f, 2.0f * pi);                       // the other leg, looking at it
        // 0.5 m from the aperture the fitted leaf is all around the 360 camera: this phase is the ZED's (its case, tour18's), so
        // the packet carries no fresh ricoh frame (no strips, no ricoh slice ⇒ the ricoh looked at nothing).
        phase("overflowing the ZED at 0.5 m", {3.0f, 4.4f}, door, 0.0f, 0.0f);
        const float L1 = r.door() ? r.door()->belief.L() : NAN;
        std::print("unseen_door_unchanged: L {:.6f} -> {:.6f} after 3 min unseen ({} -> {} views), {} REMOVE\n", L0, L1, v0,
                   r.door() ? r.door()->belief.ledger.views().size() : 0, r.removes.size());
        CHECK(r.door() != nullptr);
        CHECK(std::bit_cast<std::uint32_t>(L0) == std::bit_cast<std::uint32_t>(L1));
        CHECK(r.removes.empty());
    }

    // ── phantom_removed_three_views (spec test 3, fix round 1): no mask, no edge, from the NATURAL post-birth L ─────────────
    // The phantom is born from one false detection (6 m, 75° off), then seen face-on at the range where the compiled ZED envelope
    // expects a door most (q is largest: the vertical extent fits, the horizontal one clears the 0.10 shoulder), from standpoints
    // 40° apart, then — if it is still alive — from further distinct standpoints. Reported: at which view it is removed, and why.
    {
        // the range of largest q, face-on (the compiled envelope: min_fill 0.10, max_fill 0.60, soft 0.06)
        float best_q = 0.0f, best_r = 0.0f;
        {
            Bench b;
            const rc::DoorFitState th = shut_door();
            for (float rr = 1.5f; rr <= 6.01f; rr += 0.1f)
            {
                PlaceBelief pb;
                const auto t = b.frame(pb, th, stand(rr, 0.0f), kDoor, true, false, {}, 1);
                if (std::isfinite(t.zed_q) and t.zed_q > best_q) { best_q = t.zed_q; best_r = rr; }
            }
            std::print("phantom_removed_three_views: face-on q peaks at {:.3f} at {:.1f} m (at 2.0 m the door overflows vertically)\n",
                       best_q, best_r);
        }
        std::vector<Vec2f> S{stand(best_r, -40.0f), stand(best_r, 0.0f), stand(best_r, 40.0f)};
        for (const float rr : {best_r, best_r - 1.5f, best_r + 1.5f})   // further DISTINCT standpoints (kernel ~17° and ~1.3 m at 4 m)
            for (const float deg : {-20.0f, 20.0f, -60.0f, 60.0f, 0.0f, -40.0f, 40.0f})
                if (rr != best_r or (deg != 0.0f and deg != -40.0f and deg != 40.0f)) S.push_back(stand(rr, deg));
        // fix round 4 (ONE size prior): the phantom's fit holds w at the fit's own prior mean, so its size term is now ~0 (it was
        // -0.76 under the second, existence-only prior); its post-birth L is that much higher and the weak edge-on views need more
        // of themselves to bring it to the line. More DISTINCT standpoints (a fourth ring, and the fan's edges): same process.
        for (const float deg : {-20.0f, 20.0f, -60.0f, 60.0f, 0.0f, -40.0f, 40.0f})
            S.push_back(stand(best_r + 3.0f, deg));
        for (const float rr : {best_r, best_r - 1.5f, best_r + 1.5f})
            for (const float deg : {-80.0f, 80.0f})
                S.push_back(stand(rr, deg));
        {
        Rig r;
        r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        r.settle(stand(6.0f, -75.0f));
        const float L0 = r.door() ? r.door()->belief.L() : NAN;
        if (r.door()) std::print("phantom_removed_three_views: the phantom's one-frame fit: phi {:.0f} deg, w {:.2f}, curve {}\n",
                                 r.door()->phi_est * 57.2958f, r.door()->aperture.w, r.door()->phi_curve.size());
        int removed_at = -1;
        std::vector<float> ell;
        for (std::size_t s = 0; s < S.size() and r.door() != nullptr; ++s)
        {
            for (int k = 0; k < 20 and r.door() != nullptr; ++k) r.look(S[s], kDoor);
            if (r.door()) ell.push_back(r.door()->belief.ledger.views().back().llr);
            if (not r.removes.empty()) { removed_at = static_cast<int>(s) + 1; break; }
        }
        std::string ls;
        for (const float e : ell) ls += std::format(" {:+.3f}", e);
        std::print("phantom_removed_three_views: post-birth L {:+.3f}; {} distinct views, llrs{}; removed at standpoint {} (-1 = not "
                   "within these {})\n", L0, r.door() ? r.door()->belief.ledger.views().size() : 0, ls, removed_at, S.size());
        // ★FIX ROUND 1, REPORTED (not forced): from the natural post-birth L the phantom is NOT removed by these views. Its one-frame
        //  fit puts the leaf at ~60° (a flat φ curve), so the closed-panel envelope sees it nearly edge-on (q ≈ 0.1-0.25, ℓ ≈ −0.1 to
        //  −0.3 per view) against +3.4 from its one false hit; the compiled ZED envelope stays until refit from logs (ruling).
        // Re-derived (owner 12-13): the line is L = 0 here (Rig: C_keep = C_delete). With the view-rate model one hitless view costs at most
        // −ln π0 (kViewBlindProb: every view term, and so their s-integral, is ≥ ln π0; Sk only falls, which raises vision), so from L0 the
        // phantom cannot go before view ⌈L0 / −ln π0⌉; and it must go within these standpoints. (Off: the legacy ℓ per view is about −0.1 to
        // −0.3 and the old pin, the third view, is that model's.)
        const bool vr = rc::DoorConfig{}.exist_view_rate_model;
        const int earliest = vr ? std::max(1, static_cast<int>(std::ceil(L0 / -std::log(kViewBlindProb)))) : 3;
        std::print("phantom_removed_three_views: earliest removal the model allows: standpoint {}\n", earliest);
        CHECK(removed_at >= earliest);
        }
    }

    // ── the fit's own support (channel sup): x from the fit, one ℓ per view, no fit no term ──────────────────────────────────
    {   // a real door, well fitted (x ≈ 0.05), stays believed over the views of a tour; a fit explaining none of its support
        // (x ≈ 1) goes below the delete line within them (cmp_br3 door_6: birth (3.59,-1.91), fit 2.2 m off, L +5.51)
        const auto tour = [&](float x, bool with_support)
        {
            Rig r;
            CostEstimator costs;
            r.core.set_costs(CostEstimator::logged_default());
            r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
            r.settle(A0);
            for (const float deg : {-40.0f, 40.0f, 0.0f})
                for (int k = 0; k < 8; ++k)
                {
                    if (with_support and r.door()) r.door()->pending_fit_support = FitSupport{x, 0};
                    r.look(stand(4.0f, deg), kDoor, {{1.0f, kWallY, 0.9f}});
                }
            const float L = r.door() ? r.door()->belief.L() : -99.0f;
            std::print("support_tour: x={:.2f} support={} -> door {} L={:+.2f} removes={}\n", x, with_support, r.door() ? "alive" : "removed", L, r.removes.size());
            return std::tuple{r.door() != nullptr, L, r.removes.size()};
        };
        const auto [none_alive, none_L, none_rm] = tour(0.05f, false);
        const auto [good_alive, good_L, good_rm] = tour(0.05f, true);
        const auto [bad_alive, bad_L, bad_rm] = tour(0.99f, true);
        CHECK(none_alive and good_alive and good_L > 0.0f and none_rm == 0 and good_rm == 0);   // x ≈ 0.05 leaves a real door believed
        // x ≈ 1 removes it, by the costed line, within these three views. Re-derived (owner 12-13, #4): under the view-rate model a view whose
        // every frame reports is worth at most ln(hit_rate / false_alarm) (view_bern_llr's persistent reporter), so the support channel's
        // per-view refutation now outweighs the detector and the door goes EARLIER than the last view; the detector keeps reporting at that
        // place, and the removal forgets, so a new door is born there and carries the same misfit. What the model fixes is the removal, and
        // that the re-born door stays below a well-supported one.
        CHECK(bad_rm >= 1 and (not bad_alive or bad_L < good_L));
    }
    {   // a door with no fit gets no term: nothing pending, trace NaN, no ledger entry from the channel; pending is consumed once
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
        r.settle(A0);
        CHECK(r.door() != nullptr);
        if (r.door())
        {
            r.door()->pending_fit_support.reset();
            r.settle(A0);
            CHECK(not std::isfinite(r.door()->exist_trace.sup_x) and not std::isfinite(r.door()->exist_trace.sup_dl));
            const std::size_t n_csv = r.csv.size();
            r.door()->pending_fit_support = FitSupport{0.6f, 0};   // a moderate x: this door survives the term, and we read its trace
            r.look(stand(4.0f, 50.0f), kDoor);
            CHECK(r.door() != nullptr);
            if (r.door() == nullptr) { std::print("support_trace: door removed by x=0.6?\n"); }
            else
            {
            CHECK(std::isfinite(r.door()->exist_trace.sup_x) and std::abs(r.door()->exist_trace.sup_x - 0.6f) < 1e-6f);
            CHECK(r.door()->exist_trace.sup_dl < 0.0f);
            CHECK(not r.door()->pending_fit_support.has_value() or r.door()->pending_fit_support->x != 0.6f);   // consumed (the cycle's fit may have set a fresh one)
            CHECK(r.csv.size() > n_csv);
            // the columns are in the row: door_existence_log.csv's sup_x field (found by its header name: columns are appended at the end)
            const std::string& row = r.csv.back();
            const auto field_of = [](const std::string& s, std::size_t i)
            {
                std::size_t b = 0;
                for (std::size_t k = 0; k < i; ++k) b = s.find(',', b) + 1;
                return s.substr(b, s.find_first_of(",\n", b) - b);
            };
            const std::string hdr = kExistenceCsvHeader;
            const std::size_t i_sup = static_cast<std::size_t>(std::count(hdr.begin(), hdr.begin() + static_cast<std::ptrdiff_t>(hdr.find(",sup_x,")), ',')) + 1;
            CHECK(field_of(row, i_sup) != "nan");
            std::print("support_trace: row={}", row);
            }
        }
    }
    {   // truncated_view_pays_no_size_cost (one-model, through the core): a 40 % clipped mask of a live door is a TRIAL (its L gains existence
        // evidence) but never moves the fit, so the size term is bit-equal to before; the fit's own truncation gate holds by construction.
        Rig r(false, true);
        for (int k = 0; k < 6; ++k) r.look(A0, kDoor, {{1.0f, kWallY, 0.80f}});
        CHECK(r.door() != nullptr);
        if (r.door() != nullptr)
        {
            const float size0 = r.door()->belief.prior.size, E0 = r.door()->belief.ledger.sum();
            const std::size_t v0 = r.door()->belief.ledger.views().size();
            const float w0 = r.door()->aperture.w;
            r.look(stand(4.0f, 35.0f), kDoor, {{1.0f, kWallY, 0.80f, 0.9f, 0.4f}});   // a NEW standpoint: a new view, so the frame is a fresh trial
            std::print("truncated_view: size {} -> {}, ledger {:+.4f} -> {:+.4f}, views {} -> {}\n", size0, r.door()->belief.prior.size, E0,
                       r.door()->belief.ledger.sum(), v0, r.door()->belief.ledger.views().size());
            CHECK(r.door()->aperture.w == w0);                                            // the fit never moved (its own gate)
            CHECK(std::fabs(r.door()->belief.prior.size - size0) < 1e-3f);                // the size term only feels the one-step process noise of predict()
            CHECK(r.door()->belief.ledger.views().size() == v0 + 1 and r.door()->belief.ledger.sum() > E0);   // a trial: it adds existence evidence
        }
        // admissibility: only the truncation cliff is gone under the flag; a moving frame with an off-centre mask is still not a trial
        rc::DoorConfig on; on.exist_one_model = true; on.ai2_motion_confirm_only = true;
        rc::DoorConfig off; off.ai2_motion_confirm_only = true;
        MaskSlice still; still.trunc_frac = 0.4f; still.centroid_radius = 0.1f;
        MaskSlice moving = still; moving.trunc_frac = 0.0f; moving.centroid_radius = 10.0f; moving.motion_dotd = 1e3f;
        EgoMotion rest;
        CHECK(DoorCore::frame_admissible(still, rest, on) and not DoorCore::frame_admissible(still, rest, off));
        CHECK(not DoorCore::frame_admissible(moving, rest, on) and not DoorCore::frame_admissible(moving, rest, off));
        // the support row is weighted by 1 - trunc: a clipped view's one row says 60 % of an unclipped one
        const rc::DoorFitState th = shut_door(0.80f);
        const auto sup = [&](float trunc)
        {
            Bench b; b.cfg.exist_one_model = true; PlaceBelief pb;
            const Mat4d body = body_pose(A0, kDoor);
            const std::optional<Mat4d> rtz = body * lift(1.2);
            const CameraIntrinsics cam = zed_cam();
            const ExistenceScene scene{b.cfg, rtz, cam, b.pkt, kRoom, rc::door::RoomBand{b.cfg.exist_wall_thickness_m, b.cfg.exist_boundary_sigma_m}, b.doors};
            ExistenceFrame fr{scene, b.cfg, b.det};
            observe_place(pb, th, fr, 0, 0.0f, nullptr, -1, 0.0f, FitSupport{0.999999f, 0, 1.0f, 1.0f, trunc});
            return pb.ledger.sum();
        };
        const float s0 = sup(0.0f), s4 = sup(0.4f);
        CHECK(s0 != 0.0f and std::fabs(s4 / s0 - 0.6f) < 1e-3f);
    }
    {   // occluded_door_holds: a door that cannot be seen (the camera looks away: q = 0, p_D = 0) for 300 frames — its L is exactly what it was
        Bench b; b.cfg.exist_one_model = true;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        for (int i = 0; i < 4; ++i) b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);
        const float L0 = pb.L(), sum0 = pb.ledger.sum();
        for (int i = 0; i < 300; ++i) b.frame(pb, th, A0, {A0.x(), A0.y() - 5.0f}, true, true, {}, 0);
        std::print("occluded_door_holds: L {:+.6f} -> {:+.6f}\n", L0, pb.L());
        CHECK(std::fabs(pb.L() - L0) < 1e-6f and std::fabs(pb.ledger.sum() - sum0) < 1e-6f);
    }
    {   // a candidate has no fit: observe_place without support adds no term (the brief: never a default)
        Bench b;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        const auto t = b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);
        CHECK(not std::isfinite(t.sup_x) and not std::isfinite(t.sup_dl));
        CHECK(pb.ledger.views().size() == 1 and pb.ledger.views()[0].sup.n == 0);
    }
    {   // a lost pose (κ → 0): the fit's x changes nothing (Review Focus 1)
        const rc::DoorConfig dc;
        Bench b;
        const rc::DoorFitState th = shut_door();
        Mat6d huge = Mat6d::Identity() * 1e6;
        PlaceBelief pb;
        std::vector<FrameDetection> nodets;
        const Mat4d body = body_pose(A0, kDoor);
        const std::optional<Mat4d> rtz = body * lift(1.2);
        const CameraIntrinsics cam = zed_cam();
        const ExistenceScene scene{b.cfg, rtz, cam, b.pkt, kRoom, rc::door::RoomBand{b.cfg.exist_wall_thickness_m, b.cfg.exist_boundary_sigma_m}, b.doors};
        ExistenceFrame fr{scene, b.cfg, b.det};
        fr.rt_cov = huge;
        const auto t = observe_place(pb, th, fr, 0, 0.0f, nullptr, -1, 0.0f, FitSupport{0.99f, 0});
        std::print("support_lost_pose: sup_x {} sup_dl {} views {}\n", t.sup_x, t.sup_dl, pb.ledger.views().size());
        CHECK(std::abs(pb.ledger.sum()) < 0.02f);   // κ for a σ = 1 km pose is ~1e-4: ℓ ≈ 0, no view of weight
    }

    {   // clean31 (real DOOR_2, fit 0.23 m from it): ONE new view whose only support row is a 0.16 m sliver on the jamb, x = 1.00.
        // The trial is worth the share of the opening the mask sampled: the sliver moves the ledger by about 16 % of a full mask's ℓ.
        const auto one_view = [&](float coverage)
        {
            Bench b;
            const rc::DoorFitState th = shut_door();
            PlaceBelief pb;
            const Mat4d body = body_pose(A0, kDoor);
            const std::optional<Mat4d> rtz = body * lift(1.2);
            const CameraIntrinsics cam = zed_cam();
            const ExistenceScene scene{b.cfg, rtz, cam, b.pkt, kRoom, rc::door::RoomBand{b.cfg.exist_wall_thickness_m, b.cfg.exist_boundary_sigma_m}, b.doors};
            ExistenceFrame fr{scene, b.cfg, b.det};
            const auto t = observe_place(pb, th, fr, 0, 0.0f, nullptr, -1, 0.0f, FitSupport{0.999999f, 0, coverage});
            std::print("support_coverage: c={:.2f} sup_dl {:+.2f} sup_c {:.2f}\n", coverage, t.sup_dl, t.sup_c);
            return t.sup_dl;
        };
        const float full = one_view(1.0f), sliver = one_view(0.16f), none = one_view(0.0f);
        CHECK(full < -5.0f);                                          // a full mask the fit explains none of: a strong "absent"
        CHECK(std::abs(sliver - 0.16f * full) < 0.02f * std::abs(full));   // a sliver is a sixth of that trial
        CHECK(1.10f + sliver > -1.08f);   // clean31: door_1 stood at L = +1.10; the sliver leaves it above the delete line (it was -6.64)
        CHECK(std::abs(none) < 1e-6f);                                // a mask entirely off the opening says nothing about it
    }
    {   // clean35 (real DOOR_2, born at its opening; a ONE-viewpoint hinge flip then slid the fit 0.6-0.8 m onto plain wall,
        // sigma_s 0.42 m): a support row scored on a window that may not be on the opening is a MIXTURE — with probability q
        // (aperture_overlap) it looked at the opening, otherwise at wall that a door and no door predict alike.
        const auto one_view = [&](float overlap)
        {
            Bench b;
            const rc::DoorFitState th = shut_door();
            PlaceBelief pb;
            const Mat4d body = body_pose(A0, kDoor);
            const std::optional<Mat4d> rtz = body * lift(1.2);
            const CameraIntrinsics cam = zed_cam();
            const ExistenceScene scene{b.cfg, rtz, cam, b.pkt, kRoom, rc::door::RoomBand{b.cfg.exist_wall_thickness_m, b.cfg.exist_boundary_sigma_m}, b.doors};
            ExistenceFrame fr{scene, b.cfg, b.det};
            const auto t = observe_place(pb, th, fr, 0, 0.0f, nullptr, -1, 0.0f, FitSupport{0.999999f, 0, 1.0f, overlap});
            std::print("support_overlap: q={:.2f} sup_dl {:+.2f} sup_q {:.2f}\n", overlap, t.sup_dl, t.sup_q);
            return t.sup_dl;
        };
        const float settled = one_view(1.0f), q = rc::door::aperture_overlap(0.95f, 0.42f), loose = one_view(q), lost = one_view(0.0f);
        std::print("aperture_overlap(0.95, 0.42) = {:.3f}\n", q);
        CHECK(settled < -5.0f);                                   // a settled fit: the full trial, as before
        CHECK(std::abs(loose - std::log1p(-q) - std::log(1.0 + q / (1.0 - q) * std::exp(settled))) < 1e-3f);   // the mixture
        CHECK(loose >= std::log1p(-q) - 1e-4f);                   // bounded by P(the window was on wall)
        CHECK(0.17f + loose > -1.08f);                            // clean35: door_2 stood at L = +0.17; it was removed at -1.15
        CHECK(std::abs(lost) < 1e-6f);                            // a window certainly off the opening says nothing about it
    }
    {   // aperture_overlap: E[(w - |d|)+]/w for d ~ N(0, sigma_s)
        CHECK(rc::door::aperture_overlap(1.0f, 0.0f) == 1.0f);
        CHECK(rc::door::aperture_overlap(0.0f, 0.1f) == 0.0f);
        CHECK(std::abs(rc::door::aperture_overlap(0.95f, 0.42f) - 0.65f) < 0.01f);   // the clean35 fit (hand: 0.650)
        CHECK(rc::door::aperture_overlap(1.0f, 0.01f) > 0.99f);
        CHECK(rc::door::aperture_overlap(1.0f, 100.0f) < 0.01f);
        CHECK(rc::door::aperture_overlap(1.0f, 0.2f) > rc::door::aperture_overlap(1.0f, 0.4f));
        // Monte-Carlo agreement at one point
        double acc = 0; std::uint32_t s = 12345;
        for (int i = 0; i < 200000; ++i)
        {
            s = s * 1664525u + 1013904223u; const double u1 = (s + 0.5) / 4294967296.0;
            s = s * 1664525u + 1013904223u; const double u2 = (s + 0.5) / 4294967296.0;
            const double d = 0.3 * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
            acc += std::max(0.0, 0.8 - std::abs(d)) / 0.8;
        }
        CHECK(std::abs(rc::door::aperture_overlap(0.8f, 0.3f) - acc / 200000.0) < 0.005);
    }
    {   // the ledger's overlap persists (VL3); a VL2 record reads every frame as q = 1
        ViewLedger L;
        const std::size_t v = L.observe(Eigen::Vector2f(0.0f, -2.0f), Eigen::Vector2f(0.0f, 0.0f), Eigen::Vector2f(0.0f, 1.0f), 0.5f, 0.0f, 0);
        L.add_support(v, 0.9f, 1.0f, SupportModel{}, 0.5f);
        L.recompute(v, true);
        const auto s3 = L.serialise();
        const auto back = ViewLedger::parse(s3, true);
        CHECK(s3.starts_with("VL3"));
        CHECK(back.has_value() and std::abs(back->sum() - L.sum()) < 1e-5f);
        std::string s2 = s3; s2.replace(0, 3, "VL2"); s2 = s2.substr(0, s2.rfind(' '));   // drop sum_q: the old format
        const auto old = ViewLedger::parse(s2, true);
        ViewLedger full; const std::size_t vf = full.observe(Eigen::Vector2f(0.0f, -2.0f), Eigen::Vector2f(0.0f, 0.0f), Eigen::Vector2f(0.0f, 1.0f), 0.5f, 0.0f, 0);
        full.add_support(vf, 0.9f, 1.0f, SupportModel{}, 1.0f); full.recompute(vf, true);
        CHECK(old.has_value() and std::abs(old->sum() - full.sum()) < 1e-5f);
    }
    {   // aperture_coverage: the length of the opening sampled, not the count of returns; wall/jamb points beyond [0, w] add nothing
        rc::door::Aperture ap; ap.wall_O = {0.0f, 0.0f}; ap.wall_u = {1.0f, 0.0f}; ap.s = 2.0f; ap.w = 1.0f;
        std::vector<Eigen::Vector3f> full, sliver, wall, dense;
        for (int i = 0; i < 200; ++i) full.emplace_back(2.0f + 0.005f * i, 0.0f, 1.0f);
        for (int i = 0; i < 40; ++i) sliver.emplace_back(2.84f + 0.004f * i, 0.0f, 1.0f);       // 0.16 m at the far jamb
        for (int i = 0; i < 40; ++i) wall.emplace_back(3.05f + 0.01f * i, 0.0f, 1.0f);          // beside the opening
        for (int i = 0; i < 4000; ++i) dense.emplace_back(2.84f + 0.00004f * i, 0.0f, 1.0f);    // the same 0.16 m, 100x the returns
        const float cf = rc::door::aperture_coverage(ap, full), cs = rc::door::aperture_coverage(ap, sliver);
        const float cw = rc::door::aperture_coverage(ap, wall), cd = rc::door::aperture_coverage(ap, dense);
        std::print("aperture_coverage: full {:.2f} sliver {:.2f} wall {:.2f} dense {:.2f}\n", cf, cs, cw, cd);
        CHECK(cf > 0.95f);
        CHECK(std::abs(cs - 0.16f) < 0.035f);   // one cell (kRegSigmaRM) either way
        CHECK(cw == 0.0f);
        CHECK(std::abs(cd - cs) < 0.035f);
        CHECK(rc::door::aperture_coverage(ap, {}) == 0.0f);
    }

    // ── detector rates stay FIXED within a session (fix round 3, ruling): a phantom's many misses leave them at the CSV values ──
    {
        Rig r;
        DetectorTable csv = default_detectors();
        csv.zed.hit_rate = 0.85f; csv.zed.false_alarm = 0.03f; csv.zed.n_hit_trials = 12.0f;   // as loaded from door_detectors.csv
        r.core.set_detectors(csv);
        r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        r.settle(stand(6.0f, -75.0f));
        int frames = 0;
        for (const float rr : {4.2f, 2.7f, 5.7f})
            for (const float deg : {-60.0f, -40.0f, -20.0f, 0.0f, 20.0f, 40.0f, 60.0f})
                for (int k = 0; k < 20; ++k, ++frames) r.look(stand(rr, deg), kDoor);
        const DetectorTable& d = r.core.detectors();
        std::print("detector_rates_fixed: after {} miss frames on a phantom ({} REMOVE): zed hit {:.3f} fa {:.3f} n {:.0f}; ricoh hit {:.3f}\n",
                   frames, r.removes.size(), d.zed.hit_rate, d.zed.false_alarm, d.zed.n_hit_trials, d.ricoh.hit_rate);
        CHECK(d.zed.hit_rate == csv.zed.hit_rate and d.zed.false_alarm == csv.zed.false_alarm and d.zed.n_hit_trials == csv.zed.n_hit_trials);
        CHECK(d.ricoh.hit_rate == csv.ricoh.hit_rate and d.ricoh.false_alarm == csv.ricoh.false_alarm);
    }

    // ── birth respects cross-concept exclusion and frame admissibility (fix round 1, review I-1) ────────────────────────────
    {
        Rig claimed;
        auto in = input(++claimed.cycle, ++claimed.frame, A0, kDoor, {{1.0f, kWallY, 0.9f}});
        ObjectInfo fridge;
        fridge.id = 77; fridge.name = "fridge_1"; fridge.type = "object";
        fridge.width_m = 0.9f; fridge.depth_m = 0.6f; fridge.height_m = 2.0f;
        Mat4d T = Mat4d::Identity(); T(0, 3) = 1.0; T(1, 3) = kWallY; fridge.room_T_node = T;
        in.objects.push_back(fridge);
        claimed.step(std::move(in));
        Rig moving;
        auto im = input(++moving.cycle, ++moving.frame, A0, kDoor, {{1.0f, kWallY, 0.9f}});
        im.masks->slices[0].trunc_frac = 0.5f;   // a mask clipped by the image border: the fit would refuse this frame
        moving.step(std::move(im));
        std::print("birth exclusion: claimed by a fridge -> {} birth(s); inadmissible frame -> {} birth(s), candidate views {}\n",
                   claimed.births.size(), moving.births.size(),
                   moving.core.candidates().empty() ? 0 : moving.core.candidates().front().belief.ledger.views().size());
        CHECK(claimed.births.empty());
        CHECK(moving.births.empty());
        CHECK(not moving.core.candidates().empty() and moving.core.candidates().front().belief.ledger.views().empty());
    }

    // ── the modelled-object confusion term reaches the core (object_confusion.h, 2026-12-13, door_22): a fridge node standing against the
    //    wall over the place, its footprint only PARTLY under the detection's (as refrigerator_26 under door_22's masks: CLAIMED 43-53 %).
    //    The birth exclusion alone leaves half of every hit; with Existence.ObjectConfusion the fridge's own report explains it. ──
    {
        const auto fridge_at = [](DoorCycleInput& in)
        {
            ObjectInfo fridge;
            fridge.id = 78; fridge.name = "refrigerator_26"; fridge.type = "object";
            fridge.width_m = 0.85f; fridge.depth_m = 0.6f; fridge.height_m = 1.9f;
            Mat4d T = Mat4d::Identity(); T(0, 3) = 1.0; T(1, 3) = 5.0 - 0.3; fridge.room_T_node = T;
            in.objects.push_back(fridge);
        };
        const auto tour = [&](bool on)
        {
            Rig r(false, false, false, on);
            for (int k = 0; k < 6; ++k)
            {
                auto in = input(++r.cycle, ++r.frame, stand(3.0f, 10.0f * static_cast<float>(k) - 25.0f), kDoor, {{1.0f, kWallY, 0.9f}});
                fridge_at(in);
                r.step(std::move(in));
            }
            const float L = r.door() ? r.door()->belief.L() : (r.core.candidates().empty() ? NAN : r.core.candidates().front().belief.L());
            return std::pair{r.births.size(), L};
        };
        const auto [b_off, L_off] = tour(false);
        const auto [b_on, L_on] = tour(true);
        std::print("object confusion at the core: fridge node over the place -> off {} birth(s) L {:+.3f}; on {} birth(s) L {:+.3f}\n", b_off, L_off, b_on, L_on);
        CHECK(b_on == 0);
        CHECK(not (L_on >= L_off));
    }

    // ── a pending candidate is never removed (fix round 1, review I-3): no REMOVED row, no false-alarm trial, no C_delete ─────
    {
        Rig r;
        const DetectorTable d0 = r.core.detectors();
        for (int k = 0; k < 300; ++k)
            r.look(stand(4.0f, static_cast<float>(k % 7) * 20.0f - 60.0f), {1.0f, 0.5f}, {{1.0f, 0.5f, 0.9f}});
        const DetectorTable d1 = r.core.detectors();
        std::print("pending candidate: {} births, {} place rows, zed false_alarm {:.4f} -> {:.4f}, C_delete samples {}\n", r.births.size(),
                   r.core.places().rows().size(), d0.zed.false_alarm, d1.zed.false_alarm,
                   r.core.costs().n(CostEstimator::Kind::DeleteOrdinary));
        CHECK(r.births.empty());
        CHECK(r.core.places().rows().empty());
        CHECK(d1.zed.false_alarm == d0.zed.false_alarm and d1.ricoh.false_alarm == d0.ricoh.false_alarm);   // (fixed anyway)
        CHECK(r.core.costs().n(CostEstimator::Kind::DeleteOrdinary) == 0);
    }

    // ── the birth frame enters the newborn's belief ONCE (fix round 1, review m-9) ──────────────────────────────────────────
    {
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
        ++r.cycle; r.step(input(r.cycle, r.frame, A0, kDoor, {{1.0f, kWallY, 0.9f}}));   // the SAME frame id again
        r.settle(stand(6.0f, -75.0f));
        const auto* d = r.door();
        const double n = (d and not d->belief.ledger.views().empty()) ? d->belief.ledger.views().front().bern[0].n : -1.0;
        std::print("birth frame entries in the newborn's first view: {}\n", n);
        CHECK(n == 1.0);
    }

    // ── parked_stare_one_view: 20 Hz for 30 s from one standpoint moves L by exactly one view's llr ─────────────────────
    {
        Rig r;
        r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.door() != nullptr);
        r.settle(stand(6.0f, -75.0f));
        if (r.door())
        {
            r.door()->belief.carried += 10.0f;   // far from any line: this case is about counting, not deciding
            const float L0 = float(r.door()->belief.Sc());   // the view counts into Sc (the belief's L is saturated, spec §3.1b)
            const double rate0 = r.door()->belief.ledger.door_rate_sum();
            const std::size_t v0 = r.door()->belief.ledger.views().size();
            for (int k = 0; k < 600; ++k) r.look(stand(4.0f, 10.0f), kDoor, {}, 20.0);
            const auto& views = r.door()->belief.ledger.views();
            const float dL = float(r.door()->belief.Sc()) - L0;
            std::print("parked_stare_one_view: 600 frames at 20 Hz -> {} new view(s), dL {:.6f}, that view's llr {:.6f}\n",
                       views.size() - v0, dL, views.back().llr);
            CHECK(views.size() == v0 + 1);
            // under the view-rate model the counting channels enter through the place's rate-scale integral (view_ledger.h rate_sums), so
            // one view moves Sc by its other channels plus the change of that integral; off, door_rate_sum is 0 and llr_rate 0: the old identity
            const double expect = double(views.back().llr) - views.back().llr_rate
                                  + (r.door()->belief.ledger.view_rate_model ? r.door()->belief.ledger.door_rate_sum() - rate0 : double(views.back().llr_rate));
            std::print("    expected dL {:.6f}\n", expect);
            CHECK(std::abs(dL - expect) < 1e-4);
            CHECK(views.back().llr < 0.0f);
        }
    }

    // ── real_door_aspect_misses (spec test 4): one confirming hit view, then 20 miss views at 70° aspect at 1 m and 6 m ──
    {
        Bench b;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        pb.prior = prior_of(th, kRoom, false, {0.2f, 0.1f}, 0, 0.05f, 0.03f, true, fit_size_prior(), 0.0f);
        b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 1);
        const float hit_view = pb.ledger.views().back().llr;
        bool removed = false;
        float worst = 0.0f;
        for (int k = 0; k < 20; ++k)
        {
            const float range = k % 2 ? 6.0f : 1.0f, deg = (k / 2) % 2 ? 70.0f : -70.0f;
            const auto t = b.frame(pb, th, stand(range, deg), kDoor, true, false, {}, 2 + k);
            if (std::isfinite(t.zed_dl)) worst = std::min(worst, t.zed_dl);
            removed = removed or decide(pb.L(), Role::Ordinary, default_costs()).remove;
        }
        std::print("real_door_aspect_misses: hit view {:+.3f}, worst miss view {:+.4f}, L after 20 misses {:+.3f}, removed {}\n",
                   hit_view, worst, pb.L(), removed);
        CHECK(hit_view > 0.0f and -worst < hit_view);
        CHECK(not removed);
    }

    // ── ricoh_near_view_counts_once (replaces spec test 5): parked 1.4 m from a face-on door, the ricoh missing it for 60 s ─
    {
        Bench b;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        pb.prior = prior_of(th, kRoom, false, {0.2f, 0.1f}, 0, 0.05f, 0.03f, true, fit_size_prior(), 0.0f);
        b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 1);   // the door was confirmed once by the ZED
        b.pkt.ricoh_windows = {Vec2f(0.0f, 2.0f * std::numbers::pi_v<float>)};    // every strip processed
        const float L0 = float(pb.Sc());   // (Sc: the views' own sum; the belief's L is saturated, spec §3.1b)
        const std::size_t v0 = pb.ledger.views().size();
        for (int k = 0; k < 600; ++k)   // 60 s at 10 Hz; the ZED looks away
            b.frame(pb, th, stand(1.4f, 0.0f), {1.0f, -5.0f}, false, true, {}, 2);
        std::print("ricoh_near_view_counts_once: 600 ricoh frames at 1.4 m -> {} new view(s), dSc {:+.4f}\n", pb.ledger.views().size() - v0, float(pb.Sc()) - L0);
        CHECK(pb.ledger.views().size() == v0);              // ★the ricoh's missed frames are no trial at all (Pablo 2026-11-08): no view, no evidence
        CHECK(float(pb.Sc()) == L0);
        for (const float deg : {-50.0f, 50.0f})
            for (int k = 0; k < 600; ++k) b.frame(pb, th, stand(1.4f, deg), {1.0f, -5.0f}, false, true, {}, 2);
        const Verdict v = decide(pb.L(), Role::Route, default_costs());
        std::print("ricoh_near_view_counts_once: after 3 such standpoints L {:+.3f}, route delete line {:+.3f} -> remove {}\n",
                   pb.L(), v.delete_line, v.remove);
        CHECK(not v.remove);
    }

    // ── route_door_survives (spec test 6, core level): evidence that removes an Ordinary door leaves a route door alive ───
    {
        const auto run = [&](bool route, int max_views)
        {
            Rig r;
            r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
            r.settle(stand(6.0f, -75.0f));
            if (r.door()) { auto& b = r.door()->belief; b.carried_sc += 0.5f - float(b.Sc()); b.carried += 0.5f - b.L(); }   // a door weakly believed in: Sc = +0.5 and L = +0.5 (the misses below must reach the belief, spec §3.1b)
            int views = 0;
            for (int v = 0; v < max_views and r.removes.empty(); ++v, ++views)
                for (int k = 0; k < 5; ++k)
                {
                    auto in = input(++r.cycle, ++r.frame, stand(v % 2 ? 4.0f : 2.5f, -60.0f + 15.0f * static_cast<float>(v % 9)), kDoor, {});
                    if (route) in.route_faces = {"door_1"};
                    r.step(std::move(in));
                }
            return std::pair{views, r.removes.size()};
        };
        const auto [n_ord, rm_ord] = run(false, 200);
        const auto [n_route, rm_route] = run(true, n_ord);
        std::print("route_door_survives: ordinary removed after {} views ({}); route door after the same views: {} REMOVE\n", n_ord,
                   rm_ord, rm_route);
        CHECK(rm_ord == 1);
        CHECK(rm_route == 0);
    }

    // ── being_crossed_holds_evidence: during `executing` on its cross, evidence accumulates and no REMOVE happens ────────
    {
        Rig r;
        r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.door() != nullptr);
        r.settle(stand(6.0f, -75.0f));
        if (r.door()) { auto& b = r.door()->belief; b.carried_sc += 0.3f - float(b.Sc()); b.carried += 0.3f - b.L(); }   // Sc = +0.3 and L = +0.3: the views below cross every line
        const std::size_t v0 = r.door() ? r.door()->belief.ledger.views().size() : 0;
        float L_min = 1e9f;
        for (int v = 0; v < 30 and r.door(); ++v)
            for (int k = 0; k < 5; ++k)
            {
                auto in = input(++r.cycle, ++r.frame, stand(v % 2 ? 4.0f : 2.5f, -60.0f + 15.0f * static_cast<float>(v % 9)), kDoor, {});
                in.affordances.push_back({.node_id = 555, .exists = true, .name = "aff_door_1_cross"});
                in.executing.push_back({.from = 8, .to = 555});
                r.step(std::move(in));
                if (r.door()) L_min = std::min(L_min, r.door()->belief.L());
            }
        std::print("being_crossed_holds_evidence: {} -> {} views, L min {:+.3f}, role {}, {} REMOVE\n", v0,
                   r.door() ? r.door()->belief.ledger.views().size() : 0, L_min,
                   r.door() ? static_cast<int>(r.door()->role) : -1, r.removes.size());
        CHECK(r.door() != nullptr and r.door()->belief.ledger.views().size() > v0);
        CHECK(L_min < 0.0f);   // below the creation line and the ordinary delete line: only the role keeps it
        CHECK(r.removes.empty());
        CHECK(r.door() and r.door()->role == Role::BeingCrossed);
    }

    // ── crossed_door_has_no_delete_line (Pablo 2026-11-08): a crossing fact is proof, latched: even after the fact goes away and with L very low, no REMOVE ──
    {
        Rig r;
        r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.door() != nullptr);
        r.settle(stand(6.0f, -75.0f));
        CHECK(r.door() and not r.door()->belief.crossed);
        if (r.door())
        {
            const auto id = r.door()->node_id;
            auto in = input(++r.cycle, ++r.frame, stand(6.0f, -75.0f), kDoor, {});
            in.backed_faces = {id};                                // the exit fact, one cycle only
            r.step(std::move(in));
            CHECK(r.door() and r.door()->belief.crossing_protected() and not r.door()->belief.crossed);   // clean16: pending, not yet proof
        }
        if (r.door()) r.door()->belief.carried = -100.0f;          // the band of a swap (clean1 door_9), and more: no line can catch it
        for (int v = 0; v < 12 and r.door(); ++v)
            for (int k = 0; k < 5; ++k)
                r.step(input(++r.cycle, ++r.frame, stand(v % 2 ? 4.0f : 2.5f, -60.0f + 15.0f * static_cast<float>(v % 9)), kDoor, {}));
        CHECK(r.door() != nullptr);
        CHECK(r.removes.empty());
        CHECK(r.door() and r.door()->role == Role::BeingCrossed and std::isinf(r.door()->exist_trace.delete_line));
    }

    // ── relocalising_robot_moves_nothing (Review Focus 1): σ_xy = 3 m, heading uniform — every view's llr < 0.05 ─────────
    {
        Bench b;
        const rc::DoorFitState th = shut_door();
        Mat6d C = Mat6d::Zero();
        C(0, 0) = C(1, 1) = 9.0;
        C(2, 2) = C(3, 3) = C(4, 4) = 1e-6;
        C(5, 5) = std::numbers::pi * std::numbers::pi / 3.0;   // a heading uniform on the circle: σ² = π²/3
        PlaceBelief pb;
        float worst = 0.0f, kappa = 1.0f;
        int v = 0;
        for (const float range : {4.0f, 6.0f})
            for (const float deg : {-60.0f, -30.0f, 0.0f, 30.0f, 60.0f})
            {
                const auto t = b.frame(pb, th, stand(range, deg), kDoor, true, false, {}, ++v, C);
                if (std::isfinite(t.zed_dl)) worst = std::max(worst, std::abs(t.zed_dl));
                if (std::isfinite(t.kappa)) kappa = std::min(kappa, t.kappa);
            }
        std::print("relocalising_robot_moves_nothing: {} miss views, worst |llr| {:.4f} (kappa down to {:.3f}); sum {:+.4f}\n", v, worst,
                   kappa, pb.ledger.sum());
        CHECK(worst < 0.05f);
        // a detection while lost is about this door only in proportion to kappa: one lost hit view cannot birth a door
        PlaceBelief hb;
        hb.prior = prior_of(th, kRoom, false, {0.2f, 0.1f}, 0, 0.05f, 0.03f, true, fit_size_prior(), 0.0f);
        b.frame(hb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 1, C);
        std::print("relocalising_robot_moves_nothing: one lost HIT view llr {:+.3f} -> L {:+.3f}\n", hb.ledger.sum(), hb.L());
        CHECK(not decide(hb.L(), Role::Ordinary, default_costs()).exists);
    }

    // ── open_door_survives_face_on_views (Review Focus 2): φ posterior at 80°, the leaf mask on the open leaf ────────────
    {
        Bench b;
        rc::DoorFitState th = shut_door();
        const float d80 = 80.0f * std::numbers::pi_v<float> / 180.0f, d5 = 5.0f * std::numbers::pi_v<float> / 180.0f;
        th.leaf.phi = d80;
        th.leaf.swing = -1.0f;   // into the room (−y)
        th.leaf_pose = rc::door::leaf_pose(th.aperture, th.leaf);
        th.phi_est = d80;
        th.phi_curve = {{d80 - d5, 0.5f}, {d80, 1.0f}, {d80 + d5, 0.5f}};
        PlaceBelief pb;
        pb.prior = prior_of(th, kRoom, false, {0.2f, 0.1f}, 0, 0.05f, 0.03f, true, fit_size_prior(), 0.0f);
        pb.carried = 0.5f;   // a door barely believed in
        const Vec2f leaf_xy = th.leaf_pose.centre_xy;
        int removes = 0;
        for (int k = 0; k < 10; ++k)
        {
            b.frame(pb, th, stand(3.5f, -40.0f + 9.0f * static_cast<float>(k)), kDoor, true, false, {{leaf_xy, -1.0f, 0}}, 1 + k);
            removes += decide(pb.L(), Role::Ordinary, default_costs()).remove ? 1 : 0;
        }
        std::print("open_door_survives_face_on_views: 10 face-on views of an 80 deg leaf -> L {:+.3f}, {} REMOVE\n", pb.L(), removes);
        CHECK(removes == 0);
    }

    // ── determinism: two cores fed the same inputs write bit-identical existence rows ────────────────────────────────────
    {
        const auto run = [&]
        {
            Rig r;
            r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
            for (int k = 0; k < 40; ++k) r.look(stand(3.0f + 0.05f * static_cast<float>(k), -30.0f + 2.0f * static_cast<float>(k)), kDoor, k % 3 ? std::vector<DoorDet>{} : std::vector<DoorDet>{{1.0f, kWallY, 0.9f}});
            return r.csv;
        };
        const auto a = run(), b = run();
        CHECK(not a.empty() and a == b);
        std::print("determinism: {} existence rows, identical {}\n", a.size(), a == b);
        // csv_classic_locale: the rows under es_ES carry decimal POINTS and as many fields as the header
        if (not a.empty())
        {
            const auto fields = [](const std::string& s) { return std::ranges::count(s, ',') + 1; };
            CHECK(a.back().find('.') != std::string::npos);
            CHECK(fields(a.back()) == fields(kExistenceCsvHeader));
            CHECK(a.back().back() == '\n');
            std::print("csv_classic_locale: last row: {}", a.back());
        }
    }

    // ── ImageSource (the tape path): patches + the recorded frame_ref reproduce the full frame inside the patch ──────────
    {
        cv::Mat full(120, 200, CV_8UC1);
        for (int y = 0; y < full.rows; ++y)
            for (int x = 0; x < full.cols; ++x)
                full.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>((x * 37 + y * 91 + (x * y) % 13) & 0xFF);
        const auto ref = rc::edges::prepare_frame(full);
        ImageFrame g;
        g.format = PixelFormat::Gray8; g.width = full.cols; g.height = full.rows; g.stamp_ms = 5; g.frame_ref = ref.frame_ref;
        ImagePatch p;
        p.x0 = 40; p.y0 = 30; p.w = 60; p.h = 50;
        for (int y = p.y0; y < p.y0 + p.h; ++y)
            for (int x = p.x0; x < p.x0 + p.w; ++x) p.bytes.push_back(full.at<std::uint8_t>(y, x));
        g.patches.push_back(p);
        ImageSource src;
        const auto gen0 = src.rgb_generation();
        src.apply(g, std::nullopt);
        CHECK(src.rgb_generation() == gen0 + 1);
        CHECK(src.rgb().cols == full.cols and src.rgb().rows == full.rows);
        CHECK(src.frame_ref().has_value() and src.frame_ref().value() == ref.frame_ref);
        auto prep = rc::edges::prepare_frame(src.rgb());
        if (src.frame_ref().has_value()) prep.frame_ref = src.frame_ref().value();
        bool same = true;
        for (int y = p.y0 + 6; y < p.y0 + p.h - 6; ++y)
            for (int x = p.x0 + 6; x < p.x0 + p.w - 6; ++x)
                same = same and prep.gx.at<float>(y, x) == ref.gx.at<float>(y, x) and prep.gy.at<float>(y, x) == ref.gy.at<float>(y, x);
        CHECK(same);
    }

    // ── REVISIT SAMPLES (Task 10 fix round 1): one per place per visit, from a place that is BORN / found / removed in that visit,
    //    never from a single detection and never twice in a visit. The observable is the table's learned hazard (changes, exposure).
    constexpr std::int64_t kT0 = 1'700'000'000'000 - 60'000;   // the row was last sighted 60 s before the run starts
    const auto remembered_row = [&](Rig& r, bool removed)
    {
        PlaceRow row;
        row.room = "room_7"; row.name = "door_9"; row.xy = {1.0f, kWallY}; row.cov = Eigen::Matrix2f::Identity() * 0.04f;
        row.width = 0.9f; row.height = 2.05f; row.depth = 0.05f; row.L_evidence = removed ? -2.0f : 1.0f;
        row.last_seen_wall_ms = row.sighted_wall_ms = kT0;
        if (removed) row.removed_wall_ms = kT0;
        r.core.places().upsert(row);
    };
    {   // a candidate seeded from a remembered DOOR, born: ONE "found" sample (60 s exposure); the same visit's later frames add none
        Rig r;
        remembered_row(r, false);
        r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.births.size() == 1);
        auto h = r.core.places().hazard_state();
        std::print("revisit_found: born -> changes {} exposure {:.2f} s, door '{}' descends from '{}'\n", h.changes, h.sum_elapsed_s,
                   r.door() ? r.door()->node_name : "?", r.door() ? r.door()->place_row_name : "?");
        CHECK(h.changes == 0.0 and h.sum_elapsed_s > 59.9 and h.sum_elapsed_s < 60.5);
        CHECK(r.door() != nullptr and r.door()->place_row_name == "door_9");
        const double e0 = h.sum_elapsed_s;
        for (int k = 0; k < 30; ++k) r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});   // re-detections in the SAME visit
        h = r.core.places().hazard_state();
        CHECK(h.sum_elapsed_s == e0 and h.changes == 0.0);
        const PlaceRow row9 = *r.core.places().find("room_7", "door_9");
        const std::int64_t later = row9.sighted_wall_ms + 1000;               // the birth moved the sighting to its frame
        CHECK(not r.core.places().sample_revisit(row9, 1, true, later));   // this visit's sample is taken
        CHECK(r.core.places().sample_revisit(row9, 2, true, later));       // a NEW visit gives one
    }
    {   // a candidate seeded from a remembered REMOVED place, born: that is a change (the world changed), once
        Rig r;
        remembered_row(r, true);
        r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
        const auto h = r.core.places().hazard_state();
        std::print("revisit_removed_row_born: births {} -> changes {} exposure {:.2f} s\n", r.births.size(), h.changes, h.sum_elapsed_s);
        CHECK(r.births.size() == 1);                                   // N5: no vacuous guard - the birth must happen
        CHECK(h.changes == 1.0 and h.sum_elapsed_s > 59.9);
    }
    {   // a remembered door REMOVED in the visit (in view, judged absent): one "not found" sample; the removal's own row does not add
        Rig r;
        remembered_row(r, false);
        r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.door() != nullptr);
        // the first visit's sample was the birth's (found); a restored door that was NOT sampled yet is the removal case:
        PlaceTable& pt = r.core.places();
        PlaceRow other = *pt.find("room_7", "door_9"); other.name = "door_8"; other.xy = {-3.0f, kWallY};
        pt.upsert(other);
        r.door()->place_row_name = "door_8";
        const auto before = pt.hazard_state();
        CostEstimator cheap;
        for (int k = 0; k < 3; ++k) cheap.add(CostEstimator::Kind::DeleteOrdinary, 0.1f, "test");   // losing a door is cheap: the line is high
        r.core.set_costs(cheap);
        for (int k = 0; k < 3 and r.removes.empty(); ++k) r.look(A0, kDoor);
        const auto after = pt.hazard_state();
        std::print("revisit_removed: {} REMOVE(s) -> changes {} -> {}, exposure {:.1f} -> {:.1f} s\n", r.removes.size(), before.changes,
                   after.changes, before.sum_elapsed_s, after.sum_elapsed_s);
        CHECK(r.removes.size() == 1 and after.changes == before.changes + 1.0 and after.sum_elapsed_s > before.sum_elapsed_s + 59.0);
        CHECK(not pt.sample_revisit(other, 1, false, kT0 + 1000));   // the visit's sample is spent: a re-detection adds none
    }
    // ── a_place_refuted_by_its_height_is_not_reborn (2026-11-13, clean60 door_7, the GlassBay pane): a born door fitted 1.00 x 2.62 m
    //    (σ_h 0.024) was removed by its size term, its row keeping vision's +L (the size term is not in L_evidence); the next candidate,
    //    which measures no height, was born again — 18 times. The row's remembered height is the candidate's height measurement.
    for (const bool tall : {true, false})
    {
        Rig r;
        PlaceRow row;
        row.room = "room_7"; row.name = "door_7"; row.xy = {1.0f, kWallY}; row.cov = Eigen::Matrix2f::Identity() * 0.04f;
        row.width = 1.00f; row.height = tall ? 2.62f : 2.10f; row.height_sd = 0.024f; row.depth = 0.05f;
        row.L_evidence = 1.5f;                                   // clean60: zed +0.88, sup +0.66 — vision said door-shaped
        row.last_seen_wall_ms = row.sighted_wall_ms = kT0; row.removed_wall_ms = kT0;
        r.core.places().upsert(row);
        r.look(A0, kDoor, {{1.0f, kWallY, 1.00f}});
        const float size = r.core.candidates().empty() ? NAN : r.core.candidates().front().belief.prior.size;
        std::print("height_refuted_place ({}): births {}, candidate size term {:+.2f}\n", tall ? "2.62 m" : "2.10 m", r.births.size(),
                   r.births.empty() ? size : 0.0f);
        if (tall)
        {
            CHECK(r.births.empty());
            CHECK(not r.core.candidates().empty() and size < -9.0f);   // ≈ −19.4 × age factor (60 s at the 1/600 s prior hazard)
            CHECK(not r.core.candidates().empty() and not r.core.candidate_is_open(r.core.candidates().front()));   // not a question to chase
        }
        else
            CHECK(r.births.size() == 1);                         // a door-tall remembered place is born as before
    }

    // ── BIRTH AND SURVIVAL AGREE (fix round 3): a candidate born at L > 0 stays above its creation line on the first fitted update
    //    when nothing new was observed (the next frame looks away): the candidate was scored with the size the fit will give it ──
    for (const float w : {0.80f, 0.90f, 1.00f})
    {
        Rig r;
        r.look(A0, kDoor, {{1.0f, kWallY, w}});
        CHECK(r.births.size() == 1 and r.door() != nullptr);
        const float L_birth = r.door() ? r.door()->belief.L() : NAN;
        r.settle(A0);
        const float L_fit = r.door() ? r.door()->belief.L() : NAN;
        std::print("birth_survival_agree: w {:.2f} born L {:+.3f} -> after the first fitted update (nothing new observed) {:+.3f}; removes {}\n",
                   w, L_birth, L_fit, r.removes.size());
        CHECK(L_birth > 0.0f and L_fit > 0.0f and r.removes.empty());
    }

    // A FLICKER (the bookkeeping cases below need births and removals at one place in one visit): a weak hit view, then quiet views.
    // conf 0.667: reliability 0.9, the weak hit this flicker needs. Under the view-rate model a quiet view is ONE trial whatever its frames
    // and a one-frame view at q ≈ 0.3 says almost nothing, so the quiet looks dwell (10 frames, one standpoint) to be the refutation they
    // stand for; off, the legacy one-frame looks (unchanged).
    const auto flicker_look = [&](Rig& r, int k)
    {
        const Vec2f at = stand(3.0f + 0.25f * static_cast<float>(k / 5), static_cast<float>(k % 5) * 15.0f - 30.0f);
        if (k % 4 == 0) { r.look(at, kDoor, std::vector<DoorDet>{{1.0f, kWallY, 0.9f, 0.667f}}); return; }
        for (int f = 0; f < (rc::DoorConfig{}.exist_view_rate_model ? 10 : 1); ++f) r.look(at, kDoor, std::vector<DoorDet>{});
    };
    // ── removal_rebirth_same_visit (re-review I2/I3, ruling): a door removed and re-born at the same place IN ONE VISIT is a flicker,
    //    not a revisit: 0 hazard samples, the learned hazard unchanged (the removal's row was written THIS visit). ──
    {
        Rig r;
        CostEstimator fixed;
        fixed.add(CostEstimator::Kind::Keep, 20.0f, "csv"); fixed.add(CostEstimator::Kind::DeleteOrdinary, 3.0f, "csv");
        r.core.set_costs(fixed);   // the delete line is +1.9: the newborn falls below it on its quiet frames
        const auto h0 = r.core.places().hazard_state();
        for (int k = 0; k < 24 and (r.births.size() < 2 or r.removes.empty()); ++k)
            flicker_look(r, k);
        const auto h1 = r.core.places().hazard_state();
        std::print("removal_rebirth_same_visit: {} births, {} removes -> hazard changes {} -> {}, exposure {:.3f} -> {:.3f} s\n",
                   r.births.size(), r.removes.size(), h0.changes, h1.changes, h0.sum_elapsed_s, h1.sum_elapsed_s);
        CHECK(r.births.size() >= 2 and r.removes.size() >= 1);   // there WAS a removal then a re-birth
        CHECK(h1.changes == h0.changes and h1.sum_elapsed_s == h0.sum_elapsed_s);
    }

    // ── C_keep / C_delete are FIXED within a session (fix round 2, ruling): a run of flicker births and removals changes neither,
    //    and the events the offline tool needs are logged (removal, re-birth at the same place with its seconds, place key, stamp). ──
    {
        Rig r;
        CostEstimator fixed;
        fixed.add(CostEstimator::Kind::Keep, 20.0f, "csv"); fixed.add(CostEstimator::Kind::DeleteOrdinary, 3.0f, "csv");
        r.core.set_costs(fixed);
        const Costs c0 = r.core.costs().costs(rc::DoorConfig{}.exist_max_room_s);   // the delete line is +1.9: a door that falls below it after its birth is deleted
        for (int k = 0; k < 60; ++k)   // a hit view (born), then a few quiet frames (L is below the high line: removed), again and again
            flicker_look(r, k);
        const Costs c1 = r.core.costs().costs(rc::DoorConfig{}.exist_max_room_s);
        int rm = 0, rb = 0;
        for (const auto& l : r.cost_rows) { rm += l.starts_with("remove,") ? 1 : 0; rb += l.starts_with("rebirth,") ? 1 : 0; }
        std::print("costs_fixed: {} births, {} removes -> events: {} remove, {} rebirth; C_keep {:.1f}->{:.1f}, C_delete {:.1f}->{:.1f}\n",
                   r.births.size(), r.removes.size(), rm, rb, c0.keep_s, c1.keep_s, c0.delete_ordinary_s, c1.delete_ordinary_s);
        CHECK(r.births.size() >= 2 and r.removes.size() >= 1);                      // there WAS flicker
        CHECK(c1.keep_s == c0.keep_s and c1.delete_ordinary_s == c0.delete_ordinary_s and c1.delete_route_s == c0.delete_route_s);
        CHECK(r.core.costs().n(CostEstimator::Kind::Keep) == 1 and r.core.costs().n(CostEstimator::Kind::DeleteOrdinary) == 1);
        CHECK(rm == static_cast<int>(r.removes.size()) and rb >= 1);               // every removal and re-birth is logged
        bool well_formed = true;
        for (const auto& l : r.cost_rows) well_formed = well_formed and std::ranges::count(l, ',') == 7 and l.ends_with("\n");
        CHECK(well_formed);
    }

    // ── clean25: one clipped mask does not answer the question. A blob's width is a lower bound, so the widest it ever looked decides ──
    {
        Rig r;
        CostEstimator costs;
        costs.add(CostEstimator::Kind::Keep, 20.0f, "csv"); costs.add(CostEstimator::Kind::DeleteOrdinary, 30.0f, "csv");
        r.core.set_costs(costs);
        for (int k = 0; k < 8; ++k) r.look(stand(3.0f, 0.0f), kDoor, {{1.0f, kWallY, 1.0f, 0.46f}});
        r.look(stand(3.0f, 0.0f), kDoor, {{1.0f, kWallY, 0.08f, 0.46f}});   // the frame's size term sinks L far below the line
        CHECK(r.core.candidates().size() == 1);
        if (r.core.candidates().size() == 1)
        {
            const auto& c = r.core.candidates().front();
            std::print("clipped frame: L={:+.2f}, size {:+.2f}, best {:+.2f}\n", c.belief.L(), c.belief.prior.size, c.best_size);
            CHECK(c.belief.L() < -2.0f);
            CHECK(r.core.candidate_is_open(c));
            CHECK(r.core.candidate_question_p(c) > 0.3f);     // what a look is worth is judged the same way as the question
        }
        Rig narrow;
        narrow.core.set_costs(costs);
        for (int k = 0; k < 8; ++k) narrow.look(stand(3.0f, 0.0f), kDoor, {{1.0f, kWallY, 0.12f, 0.46f}});   // never wider: it is not a door-sized thing
        CHECK(narrow.core.candidates().size() == 1);
        if (narrow.core.candidates().size() == 1) CHECK(not narrow.core.candidate_is_open(narrow.core.candidates().front()));
    }

    // ── a promoted room with no door: places along its walls are open questions, retired once a door is known (clean27, 2026-11-09) ──
    {
        Rig r;
        r.look(stand(3.0f, 0.0f), kDoor);
        const std::string room = r.core.room_name();
        CHECK(r.core.hypothesise_place(room, Vec2f(-2.0f, 5.0f), true));
        CHECK(r.core.hypothesise_place(room, Vec2f(-2.05f, 5.0f), true));     // the same place: one question
        CHECK(r.core.hypothesise_place(room, Vec2f(4.0f, 5.0f)));             // not a wall seed
        CHECK(not r.core.hypothesise_place("another_room", Vec2f(0.0f, 5.0f)));
        CHECK(r.core.candidates().size() == 2);
        if (r.core.candidates().size() == 2) CHECK(r.core.candidate_is_open(r.core.candidates().front()));
        r.core.retire_wall_seeds(room);
        CHECK(r.core.candidates().size() == 1 and not r.core.candidates().front().wall_seed);
    }

    // ── an undecided candidate is an open question, and only a new standpoint can answer it (clean23, 2026-11-09) ──
    {
        Rig r;
        CostEstimator costs;
        costs.add(CostEstimator::Kind::Keep, 20.0f, "csv"); costs.add(CostEstimator::Kind::DeleteOrdinary, 30.0f, "csv");   // delete line -ln(1.5) = -0.41: between the open L and the refused L of this case
        r.core.set_costs(costs);
        for (int k = 0; k < 8; ++k) r.look(stand(3.0f, 0.0f), kDoor, {{1.0f, kWallY, 1.0f, 0.46f}});   // one view of a borderline mask: not born, not refused
        CHECK(r.births.empty());
        CHECK(r.core.candidates().size() == 1);
        if (r.core.candidates().size() == 1)
        {
            const auto& c = r.core.candidates().front();
            std::print("open question: L={:+.2f}, views {}\n", c.belief.L(), c.belief.ledger.views().size());
            CHECK(r.core.candidate_is_open(c));
            CHECK(not r.core.candidate_view_is_new(c, stand(3.0f, 0.0f)));    // the view it already has
            CHECK(r.core.candidate_view_is_new(c, stand(3.0f, 60.0f)));       // another bearing is another trial
        }
        // an empty view of the place, and more of them: the costed line refuses it, the question is closed
        for (int v = 0; v < 6; ++v)
            for (int k = 0; k < 6; ++k) r.look(stand(2.5f + 0.3f * static_cast<float>(v), -60.0f + 24.0f * static_cast<float>(v)), kDoor);
        CHECK(r.births.empty());
        if (r.core.candidates().size() == 1)
        {
            std::print("refused: L={:+.2f}\n", r.core.candidates().front().belief.L());
            CHECK(not r.core.candidate_is_open(r.core.candidates().front()));
        }
    }

    // ── a_door_at_the_end_of_a_wall (2026-11-11, clean50 door_3): the existence prior carries the extent term (place_prior.h), the
    //    wall from the fit's own definition (door_carrying_wall). The top wall ends at x = −5: a 1.0 m door centred at −4.70 has its
    //    west jamb 0.20 m past the end and pays; the same door at −4.45 (5 cm of wall beside its post) barely pays; mid-wall pays
    //    nothing; a proto outline (a frontier, no wall end known) pays nothing; and the term is REPLACED with the prior (total()).
    {
        const auto prior_at = [&](float x, bool proto)
        {
            const rc::DoorFitState th = typical_door_at({x, kWallY}, 1.0f, rc::DoorConfig{}.door_prior_h_m, kRoom);
            return prior_of(th, kRoom, proto, {0.2f, 0.1f}, 0, 0.05f, 0.03f, true, fit_size_prior(), 0.0f, 0.05f, 0.05f);
        };
        const auto over = prior_at(-4.70f, false), truth = prior_at(-4.45f, false), mid = prior_at(1.0f, false), front = prior_at(-4.70f, true);
        std::print("door at the end of a wall: extent over {:+.3f} truth {:+.3f} mid-wall {:+.4f} proto {:+.3f}\n",
                   over.extent, truth.extent, mid.extent, front.extent);
        CHECK(over.extent < -1.5f);
        CHECK(truth.extent > -0.5f and truth.extent < 0.0f);
        CHECK(std::abs(mid.extent) < 1e-4f);
        CHECK(front.extent == 0.0f);
        CHECK(std::abs(over.total() - (over.band + over.base_rate + over.size + over.extent)) < 1e-5f);
    }

    // ═══ ONE MODEL, Task 7: every mask is shared among aperture, leaf, new door and clutter ═══════════════════════════════════════
    // ── open_leaf_confirms_restored_door (chat_e2e18): a restored OPEN door whose leaf stands 90° side-on, the swing belief on the WRONG
    //    side (0.9). The fit's support x must come from all four hinge × swing hypotheses: the single-swing marginal called the mask all
    //    clutter (x = 1.00) and the sup channel removed the door; the four-branch x is ~0 and the same 30 views confirm it.
    {
        const auto sup_sum = [&](bool four_branch)
        {
            Rig r(false, true);
            r.look(A0, kDoor, {{1.0f, kWallY, 0.9f}});
            r.settle(A0);
            if (r.door() == nullptr) return std::pair{-99.0f, -99.0f};
            const rc::door::Aperture ap = r.door()->aperture;
            rc::DoorBeliefParams bp;
            bp.thickness = 0.05f; bp.floor_z = 0.0f; bp.wall_u = ap.wall_u; bp.wall_O = ap.wall_O;
            bp.leaf = {1.5708f, rc::door::HingeSide::Near, +1.0f};
            rc::DoorBelief b({ap.s, ap.w, ap.h}, bp);
            rc::door::LeafChannel ch;
            const auto lp = rc::door::gaussian_log_prior(0.0f, 2.0944f, 25, 1.5708f, 0.02f);
            for (auto& f : ch.phi) f.reset(lp);
            ch.hinge.prior = 11.0;               // hinge Near, sure
            ch.swing.prior = std::log(0.9 / 0.1);   // swing +1 believed at 0.9: the leaf really swings the other way
            std::vector<Eigen::Vector3f> pts;
            const auto pose = rc::door::leaf_pose(ap, {1.5708f, rc::door::HingeSide::Near, -1.0f});
            for (int i = 0; i <= 12; ++i)
                for (int j = 0; j <= 12; ++j)
                    pts.push_back(rc::door::leaf_point(pose, pose.half_w * (-1.0f + 2.0f * float(i) / 12.0f), 0.0f, pose.centre_z + pose.half_h * (-0.9f + 1.8f * float(j) / 12.0f)));
            const float R = 0.03f * 0.03f;
            std::vector<std::pair<float, float>> curve;
            for (int k = 0; k < 25; ++k) curve.push_back({2.0944f * float(k) / 24.0f, k == 18 ? 1.0f : 1e-6f});
            const float x = four_branch ? b.clutter_fraction_leaf_marginal(pts, R, ch) : b.clutter_fraction_leaf_marginal(pts, R, curve);
            float sum = 0.0f;
            for (int v = 0; v < 30 and r.door(); ++v)
            {
                r.door()->pending_fit_support = FitSupport{x, 0, 0.09f};
                r.look(stand(4.0f, -60.0f + 15.0f * static_cast<float>(v % 9)), kDoor, {{1.0f, kWallY, 0.9f}});
                if (r.door() and std::isfinite(r.door()->exist_trace.sup_dl)) sum += r.door()->exist_trace.sup_dl;
            }
            std::print("open_leaf_confirms_restored_door: {} branches x={:.3f} -> sup dl over 30 frames {:+.2f}, door {}\n", four_branch ? "four" : "one", x, sum, r.door() ? "alive" : "removed");
            return std::pair{x, sum};
        };
        const auto [x_one, s_one] = sup_sum(false);
        const auto [x_four, s_four] = sup_sum(true);
        CHECK(x_one > 0.5f and s_one < -1.0f);   // today's single-swing marginal refutes the open door (the 30 frames' sup term sums to -2.4)
        CHECK(x_four < 0.1f and s_four > s_one + 1.0f);   // the four-branch one does not: its support term is a confirmation at coverage 0.09, ~0 net
    }
    // ── being_crossed_never_removed (Review Focus 5): all masks to clutter, the door being crossed: evidence accumulates, never a REMOVE
    {
        Rig r(false, true);
        r.look(stand(6.0f, -75.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.door() != nullptr);
        r.settle(stand(6.0f, -75.0f));
        for (int v = 0; v < 30 and r.door(); ++v)
            for (int k = 0; k < 5; ++k)
            {
                // masks that are clutter (a door-class mask far from every wall), the cross running
                auto in = input(++r.cycle, ++r.frame, stand(v % 2 ? 4.0f : 2.5f, -60.0f + 15.0f * static_cast<float>(v % 9)), kDoor, {{-3.0f, 0.0f, 0.9f}});
                in.affordances.push_back({.node_id = 555, .exists = true, .name = "aff_door_1_cross"});
                in.executing.push_back({.from = 8, .to = 555});
                r.step(std::move(in));
            }
        std::print("one_model being_crossed_never_removed: door {} role {} {} REMOVE\n", r.door() ? "alive" : "gone", r.door() ? static_cast<int>(r.door()->role) : -1, r.removes.size());
        CHECK(r.door() != nullptr and r.removes.empty());
        CHECK(r.door() and r.door()->role == Role::BeingCrossed);
    }
    // ── parked_phantom_never_born: 600 frames at ONE standpoint, door-class masks at the FITTED false-alarm rate (etc/door_detectors_fitted.csv, zed
    //    hit .938 FA .194: a detection on 19.4 % of the frames) at one place. Neither the mid-room place nor the wall place may ever birth a door:
    //    a view's hit fraction is a Beta(1,1) posterior mean (one frame cannot decide it) and a mask's MAP cause at a wall is not a certain door.
    {
        const DetectorTable fitted = load_detectors(std::string(AGENT_DIR) + "/etc/door_detectors_fitted.csv");
        const auto parked = [&](float y, int frames)
        {
            Rig r(false, true);
            r.core.set_detectors(fitted);
            r.core.set_costs(CostEstimator::logged_default());   // the agent's own line (-1.08), not the Rig's equal costs (line 0, where L = 0.00 jitter flickers)
            const Vec2f at{1.0f, y - 4.0f};
            for (int f = 0; f < frames; ++f)
            {
                const bool hit = (f * 194) / 1000 != ((f + 1) * 194) / 1000;   // a detection on 19.4 % of the frames, regularly spread
                r.look(at, {1.0f, y}, hit ? std::vector<DoorDet>{{1.0f, y, 0.9f}} : std::vector<DoorDet>{});
            }
            std::print("parked_phantom (y={:.2f}, {} frames): {} births, {} removes\n", y, frames, r.births.size(), r.removes.size());
            return r.births.size();
        };
        CHECK(parked(0.0f, 600) == 0);
        // wall place: ONE early birth, refuted (or not) by the following frames, is the model's honest answer; the failure was the flicker
        CHECK(parked(kWallY, 600) <= 1);
    }
    {   // a real, centred door is still born (fitted table): the frames it needs at 90 % reporting
        Rig r(false, true);
        r.core.set_detectors(load_detectors(std::string(AGENT_DIR) + "/etc/door_detectors_fitted.csv"));
        int f = 0;
        for (; f < 200 and r.births.empty(); ++f) r.look(stand(2.5f, 0.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        std::print("real_door_fitted_table: born after {} frame(s)\n", f);
        CHECK(not r.births.empty());
    }
    // ── good_views_fewer_frames: the detector reports a near, centred door on most frames and a far, oblique one on few, so the near one is born
    //    after fewer frames (the rate of reports is the view's q; nothing else differs)
    {
        const auto frames_to_birth = [&](const Vec2f& at, float deg_unused, double q)
        {
            (void) deg_unused;
            Rig r(false, true);
            int f = 0;
            for (; f < 400 and r.births.empty(); ++f)
            {
                const bool hit = std::floor(double(f + 1) * q) > std::floor(double(f) * q);
                r.look(at, kDoor, hit ? std::vector<DoorDet>{{1.0f, kWallY, 0.9f}} : std::vector<DoorDet>{});
            }
            return r.births.empty() ? 400 : f;
        };
        const int near_f = frames_to_birth(stand(2.5f, 0.0f), 0.0f, 0.9), far_f = frames_to_birth(stand(7.0f, 70.0f), 70.0f, 0.15);
        std::print("good_views_fewer_frames: near centred {} frames, far oblique {} frames\n", near_f, far_f);
        CHECK(near_f < far_f);
    }

    // ── Task 8 (S3): two labels at one hole compete; there is no separation distance and no merge ───────────────────────────────────────────
    //    mirror_of_crossed_door_falls: a crossed door (certain) and masks 0.17 m beside it (dm12's entry mirror): a second door is never
    //    born there, or it falls below the delete line within 60 frames; the crossed door stays throughout.
    {
        // The mirror place (1.17 m) is looked at first, alone: a label is born there with evidence. Then the crossed door's place (1.0 m,
        // 0.17 m away) is fed the same masks with the crossing running: the two labels compete for them, and one hole stays ONE door at the
        // end (the first label explains the second's masks, or the second falls below its delete line within 60 frames).
        Rig r(false, true);
        r.core.set_costs(CostEstimator::logged_default());
        for (int v = 0; v < 6; ++v) r.look(stand(4.0f, 0.0f, 1.17f), {1.17f, kWallY + 0.01f}, {{1.17f, kWallY, 0.9f}});
        const std::size_t before = r.w.st.size() + r.core.candidates().size();
        std::size_t max_near = 0;
        for (int v = 0; v < 130; ++v)
        {
            auto in = input(++r.cycle, ++r.frame, stand(v % 2 ? 4.0f : 2.5f, -45.0f + 15.0f * static_cast<float>(v % 7), 1.1f), kDoor,
                            {{1.0f, kWallY, 0.9f}, {1.17f, kWallY, 0.9f}});
            in.affordances.push_back({.node_id = 555, .exists = true, .name = "aff_door_1_cross"});
            in.executing.push_back({.from = 8, .to = 555});
            r.step(std::move(in));
            if (v % 5 == 0) r.core.hypothesise_place("room_7", {1.0f, kWallY}, true);   // the second label keeps being proposed at the crossed door's place
            std::size_t near = 0;
            for (const auto& [id, st] : r.w.st) if (st.aperture.centre_xy().x() > 0.7f and st.aperture.centre_xy().x() < 1.5f) ++near;
            if (v >= 60 + 6) max_near = std::max(max_near, near);   // 60 frames to fall
        }
        std::print("mirror_of_crossed_door_falls: seeded before {}, births {}, removes {}, doors at the hole after 60 frames: at most {}\n", before, r.births.size(), r.removes.size(), max_near);
        CHECK(before > 0 and max_near == 1);
    }
    {   // the plan's scenario: the CROSSED door first, then a mirror candidate 0.17 m from it fed the same masks
        Rig r(false, true);
        r.core.set_costs(CostEstimator::logged_default());
        r.look(stand(4.0f, 0.0f), kDoor, {{1.0f, kWallY, 0.9f}});
        const std::uint64_t crossed = r.w.st.empty() ? 0 : r.w.st.begin()->first;
        CHECK(crossed != 0);
        bool crossed_always = true, mirror_late = false;
        for (int v = 0; v < 130 and crossed != 0; ++v)
        {
            auto in = input(++r.cycle, ++r.frame, stand(v % 2 ? 4.0f : 2.5f, -45.0f + 15.0f * static_cast<float>(v % 7), 1.1f), kDoor,
                            {{1.0f, kWallY, 0.9f}, {1.17f, kWallY, 0.9f}});
            in.affordances.push_back({.node_id = 555, .exists = true, .name = "aff_door_1_cross"});
            in.executing.push_back({.from = 8, .to = 555});
            r.step(std::move(in));
            if (v % 5 == 0) r.core.hypothesise_place("room_7", {1.17f, kWallY}, true);   // the mirror label, re-proposed
            crossed_always = crossed_always and r.w.st.contains(crossed);
            if (v >= 60)
                for (const auto& [id, st] : r.w.st)
                    if (id != crossed and std::abs(st.aperture.centre_xy().x() - 1.17f) < 0.3f and st.belief.L() >= 0.0f) mirror_late = true;
        }
        std::print("mirror_of_crossed_door_first: crossed door {} throughout, {} births, mirror a live door after 60 frames: {}\n",
                   crossed_always ? "stays" : "LOST", r.births.size(), mirror_late ? "YES" : "no");
        CHECK(crossed_always);
        CHECK(not mirror_late);
        CHECK(crossed != 0 and r.w.st.contains(crossed) and r.w.st.at(crossed).role == Role::BeingCrossed);   // the crossed door held the BeingCrossed role (no delete line) throughout
    }
    //    one_hole_two_labels: a live door and a pending candidate 0.25 m apart are ONE hole under two labels, not two doors: the "another
    //    door on this wall" cost is charged by how DISTINCT the other place is: a door 0.25 m away costs about half the second-door cost
    //    (-2.26 against -4.60 at sd 0.1 and 0.2 m), one 1.0 m away nearly all of it (-4.39). (tape_dm: door_4 and place_98, 0.25 m apart, each charged the other as a second door, both fell.)
    {
        const WallRates rates{};
        const float first = wall_base_rate(rates, {}), another = wall_base_rate(rates, std::array<float, 1>{1.0f});
        const float v = 0.1f * 0.1f + 0.2f * 0.2f;   // a fitted door's and a candidate's position variances
        const float near_cost = wall_base_rate(rates, std::array<float, 1>{0.95f * place_distinctness(0.25 * 0.25, v)});
        const float far_cost = wall_base_rate(rates, std::array<float, 1>{0.95f * place_distinctness(1.0 * 1.0, v)});
        std::print("one_hole_two_labels: first {:.3f} another {:.3f}; a certain-ish door 0.25 m away -> {:.3f}, 1.0 m away -> {:.3f}\n", first, another, near_cost, far_cost);
        CHECK(near_cost > first - 0.5f * (first - another));   // nearer the first-door rate than the second-door one
        CHECK(far_cost < first - 0.9f * (first - another) * 0.95f);
        CHECK(place_distinctness(0.0, v) == 0.0f and place_distinctness(100.0, v) > 0.999f);
    }
    //    one_hole_order: a door and a pending place at ONE hole (0.25 m apart) charge each other the same whichever was created first:
    //    other_p_on_wall read from each side, both creation orders (the live door explains and erases the candidate on the next step,
    //    so the pair is read right after the cycle in which both exist)
    {
        const auto charges = [&](bool door_first)
        {
            Rig r(false, true);
            r.core.set_costs(CostEstimator::logged_default());
            const Vec2f at = stand(4.0f, 0.0f);
            if (door_first) r.look(at, kDoor, {{1.0f, kWallY, 0.9f}}); else r.look(at, kDoor);
            const bool ok = r.core.hypothesise_place("room_7", {1.25f, kWallY}, true);
            if (not door_first) r.look(at, kDoor, {{1.0f, kWallY, 0.9f}});
            CHECK(ok and r.w.st.size() == 1);
            const std::vector<Vec2f> poly(kRoom.begin(), kRoom.end());
            const std::vector<int> groups(poly.size(), 0);
            if (r.w.st.empty()) return std::pair{-1.0f, -1.0f};
            if (r.core.candidates().empty()) r.core.hypothesise_place("room_7", {1.25f, kWallY}, true);
            const auto& c = r.core.candidates().front();
            r.core.last_p_door_[r.w.st.begin()->first] = 0.9f;
            r.core.last_p_cand_[c.key] = 0.6f;
            const Vec2f dc = r.w.st.begin()->second.aperture.centre_xy();
            const auto on_door = r.core.other_p_on_wall(2, poly, std::vector<int>{0, 1, 2, 3}, r.w.st.begin()->first, ~std::uint64_t{0}, dc, 0.05f);
            const auto on_cand = r.core.other_p_on_wall(2, poly, std::vector<int>{0, 1, 2, 3}, ~std::uint64_t{0}, c.key, c.xy, c.var);
            const float cd = on_door.empty() ? NAN : on_door.front(), cc = on_cand.empty() ? NAN : on_cand.front();
            std::print("one_hole_order: door_first {}: charge on the door {:.4f}, on the candidate {:.4f}\n", door_first, cd, cc);
            return std::pair{cd, cc};
        };
        const auto [d1, c1] = charges(true);
        const auto [d2, c2] = charges(false);
        CHECK(std::isfinite(d1) and std::isfinite(c1) and std::abs(d1 - d2) < 1e-6f and std::abs(c1 - c2) < 1e-6f);
    }
    //    S10 live_door_explains: a remembered place at a live door's hole is explained (its note is adopted into that door); one 1.5 m away is not
    {
        Rig r(false, true);
        r.core.set_costs(CostEstimator::logged_default());
        const Vec2f at = stand(4.0f, 0.0f);
        for (int v = 0; v < 6; ++v) r.look(at, kDoor, {{1.0f, kWallY, 0.9f}});
        CHECK(r.w.st.size() == 1);
        if (not r.w.st.empty())
        {
            const Vec2f dc = r.w.st.begin()->second.aperture.centre_xy();
            // the CALLER's room: its outline and the ids of its doors (the core's own outline is not consulted: at restore time it may be empty or the room left)
            const rc::door::RoomBand band{0.2f, 0.1f};
            const std::vector<std::uint64_t> mine{r.w.st.begin()->first};
            const bool near = r.core.live_door_explains(kRoom, band, false, mine, dc + Vec2f(0.3f, 0.0f), 0.04f);
            const bool far = r.core.live_door_explains(kRoom, band, false, mine, dc + Vec2f(1.5f, 0.0f), 0.04f);
            // a live door of ANOTHER room at the same coordinates is ignored (it is not in the restore room's door list)
            const bool other_room = r.core.live_door_explains(kRoom, band, false, std::vector<std::uint64_t>{12345}, dc + Vec2f(0.3f, 0.0f), 0.04f);
            std::print("live_door_explains: 0.3 m {}, 1.5 m {}, other room's door at 0.3 m {}\n", near, far, other_room);
            CHECK(not other_room);
            CHECK(near and not far);
        }
    }
    //    two_real_doors_close_both_live: two true doors 1.0 m apart on one wall, each with its own masks: both are born and both stay.
    {
        Rig r(false, true);
        r.core.set_costs(CostEstimator::logged_default());
        for (int v = 0; v < 90; ++v)
            r.look(stand(v % 2 ? 4.0f : 3.0f, -20.0f + 10.0f * static_cast<float>(v % 5), 1.5f), {1.5f, kWallY + 0.01f}, {{1.0f, kWallY, 0.85f}, {2.0f, kWallY, 0.85f}});
        std::print("two_real_doors_close_both_live: {} doors, {} births, {} removes, {} candidates\n", r.w.st.size(), r.births.size(), r.removes.size(), r.core.candidates().size());
        for (const auto& d : r.births) std::print("  BIRTH cycle {} {} ({:.2f},{:.2f})\n", d.cycle, d.name, d.a, d.b);
        for (const auto& d : r.removes) std::print("  REMOVE cycle {} {} {}\n", d.cycle, d.name, d.note);
        CHECK(r.w.st.size() == 2);
        //    the wall's count posterior is computed jointly in the cycle: no start-up fall and re-birth (the previous-cycle charge made both fall and be re-born)
        CHECK(r.removes.empty());
        CHECK(r.births.size() == 2);
        //    removing_one_frees_other: with one gone the other's rate returns to the first-door value within one cycle
        if (r.w.st.size() == 2)
        {
            const float first = std::log(0.4f / 0.6f);
            const std::uint64_t keep = std::next(r.w.st.begin())->first, drop = r.w.st.begin()->first;
            const float paid = r.w.st.at(keep).belief.prior.base_rate;
            r.w.st.erase(drop);
            const float kept_x = r.w.st.at(keep).aperture.centre_xy().x();   // (the unordered map decides which of the two stays: look at ITS mask)
            r.look(stand(4.0f, 0.0f, kept_x), {kept_x, kWallY + 0.01f}, {{kept_x, kWallY, 0.85f}});
            std::print("removing_one_frees_other: base_rate {:.3f} -> {:.3f} (first {:.3f}); {} candidate(s):", paid, r.w.st.at(keep).belief.prior.base_rate, first, r.core.candidates().size());
            for (const auto& c : r.core.candidates()) std::print(" place_{} ({:.2f},{:.2f}) L={:+.2f} base {:+.2f} wall_seed {}", c.key, c.xy.x(), c.xy.y(), c.belief.L(), c.belief.prior.base_rate, c.wall_seed);
            std::print("\n");
            CHECK(paid < first - 1.0f);
            CHECK(std::abs(r.w.st.at(keep).belief.prior.base_rate - first) < 1e-4f);
        }
    }

    //    second_real_door_one_metre_on_is_born_one_currency (final review 9, item 9 R_eff): with Existence.OneCurrency a door has been seen alone (its along-wall belief
    //    still broad, sd ~ 0.6 m) when a second REAL door appears 1.0 m along the same wall: the new door's cause is the marginal over its own across-wall position, so
    //    it is not drowned by the young door's cause and is born; both stay and nobody is re-born.
    {
        Rig r(false, true, true);
        r.core.set_costs(CostEstimator::logged_default());
        for (int v = 0; v < 30; ++v)
            r.look(stand(v % 2 ? 4.0f : 3.0f, -20.0f + 10.0f * static_cast<float>(v % 5), 1.0f), {1.0f, kWallY + 0.01f}, {{1.0f, kWallY, 0.85f}});
        const std::size_t alone = r.births.size();
        for (int v = 0; v < 90; ++v)
            r.look(stand(v % 2 ? 4.0f : 3.0f, -20.0f + 10.0f * static_cast<float>(v % 5), 1.5f), {1.5f, kWallY + 0.01f}, {{1.0f, kWallY, 0.85f}, {2.0f, kWallY, 0.85f}});
        std::print("second_real_door_one_metre_on_one_currency: {} doors, {} births ({} before the second), {} removes\n", r.w.st.size(), r.births.size(), alone, r.removes.size());
        for (const auto& d : r.births) std::print("  BIRTH cycle {} {} ({:.2f},{:.2f})\n", d.cycle, d.name, d.a, d.b);
        for (const auto& d : r.removes) std::print("  REMOVE cycle {} {} {}\n", d.cycle, d.name, d.note);
        CHECK(alone == 1);
        CHECK(r.w.st.size() == 2);
        CHECK(r.births.size() == 2);
        CHECK(r.removes.empty());
    }
    {   // Task 8b A: a door whose leaf is open is not reported by the detector like a shut one (hit_rate_open): the ZED reporting nothing for
        // 40 frames while the leaf is open (P(open) = 1) leaves L within 0.5 of where the shut-leaf look left it; the old pooled rate dropped it
        const auto run = [&](float h_open_zed)
        {
            Bench b; b.cfg.exist_one_model = true; b.det.zed.hit_rate_open = h_open_zed;
            const rc::DoorFitState th = shut_door();
            PlaceBelief pb;
            b.cfg.ricoh_birth_p_open = 0.0f;
            for (int i = 0; i < 4; ++i) b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);
            const float L0 = pb.L();
            b.cfg.ricoh_birth_p_open = 1.0f;   // the leaf opens (the place has no leaf belief: its prior)
            for (int i = 0; i < 40; ++i) b.frame(pb, th, A0, kDoor, true, false, {}, i + 1);   // (a visit each: the ledger keeps visits apart, so the misses are not averaged into the hit view)
            return std::pair{L0, pb.L()};
        };
        const auto [L0o, L1o] = run(0.05f);
        const auto [L0s, L1s] = run(-1.0f);   // not fitted: = hit_rate, the old model
        std::print("open_leaf_misses: with hit_rate_open L {:+.3f} -> {:+.3f}; without {:+.3f} -> {:+.3f}\n", L0o, L1o, L0s, L1s);
        CHECK(std::fabs(L1o - L0o) < 0.5f);
        CHECK(L1s < L0s - 0.5f);
        // an older table (no hit_rate_open row) loads with hit_rate_open = hit_rate: the same numbers as before the row existed
        const DetectorModel m = default_detectors().zed;
        CHECK(with_leaf_state(m, 0.7f).hit_rate == m.hit_rate);
    }
    {   // Task 8b C(i): a mask the hit channel calls noise (YOLO score 0.35, P(genuine) ~ 0.01) cannot bear a place on support alone
        const rc::DoorFitState th = shut_door(0.80f);
        const auto sup = [&](float conf)
        {
            Bench b; b.cfg.exist_one_model = true; PlaceBelief pb;
            const Mat4d body = body_pose(A0, kDoor);
            const std::optional<Mat4d> rtz = body * lift(1.2);
            const CameraIntrinsics cam = zed_cam();
            const ExistenceScene scene{b.cfg, rtz, cam, b.pkt, kRoom, rc::door::RoomBand{b.cfg.exist_wall_thickness_m, b.cfg.exist_boundary_sigma_m}, b.doors};
            ExistenceFrame fr{scene, b.cfg, b.det};
            observe_place(pb, th, fr, 0, 0.0f, nullptr, -1, 0.0f, FitSupport{0.05f, 0, 1.0f, 1.0f, 0.0f, conf});
            return pb.ledger.sum();
        };
        const float lo = sup(0.35f), hi = sup(0.80f);
        std::print("support_by_genuineness: conf 0.35 -> {:+.4f}, conf 0.80 -> {:+.4f}\n", lo, hi);
        CHECK(hi > 0.3f and lo < 0.1f * hi);
    }
    {   // Task 8b: one frame of a view that can hardly report (q = 0.08) and did not is no evidence for the door (the Beta pseudo-hits scale with q)
        ViewLedger L; L.beta_hit_fraction = true; L.ricoh_counts_misses = true;
        const DetectorModel m = default_detectors().zed;
        const std::size_t v = L.observe({0.f, 0.f}, {2.f, 1.f}, {0.f, 1.f}, 1.0f, 0.0f, 0);
        L.add_bernoulli(v, Channel::Zed, 0.08f, m, 0.002f);
        L.recompute(v, false);
        std::print("beta_prior_scales_with_q: one q=0.08 frame -> {:+.4f}\n", L.sum());
        CHECK(L.sum() < 0.0f and std::fabs(L.sum() + 0.0369f) < 0.003f);   // the n/(n+1) = 1/2 factor on the one frame's miss term
    }

    {   // Task 8b fix round 1: the leaf's uncovered share (DoorBelief::leaf_p_open) and its wiring into p_D
        const auto channel_at = [](std::size_t k)   // all four branches certain of the grid step k (25 steps over 0..phi_max)
        {
            rc::door::LeafChannel ch;
            for (auto& ph : ch.phi) { std::vector<double> lp(25, -1e9); lp[k] = 0.0; ph.reset(lp); }
            return ch;
        };
        const rc::DoorBelief bel;
        const float phi_max = rc::DoorConfig{}.phi_max_rad;
        const double shut = bel.leaf_p_open(channel_at(0), phi_max), tenth = bel.leaf_p_open(channel_at(2), phi_max),
                     wide = bel.leaf_p_open(channel_at(24), phi_max);
        const double want10 = 1.0 - std::cos(double(phi_max) * 2.0 / 24.0);
        std::print("leaf_p_open: shut {:.4f}, grid step 2 {:.4f} (1-cos {:.4f}), phi_max {:.4f}\n", shut, tenth, want10, wide);
        CHECK(shut < 1e-6 and std::fabs(tenth - want10) < 1e-3 and std::fabs(wide - 1.0) < 1e-3);
        CHECK(std::isnan(bel.leaf_p_open(rc::door::LeafChannel{}, phi_max)));   // no phi filter yet: NaN, the caller takes its prior
        // wiring: with an initialised leaf belief the place's p_D follows it (NOT the no-belief fallback, which is 0 here)
        const auto run = [&](std::size_t k)
        {
            Bench b; b.cfg.exist_one_model = true; b.cfg.ricoh_birth_p_open = 0.0f; b.det.zed.hit_rate_open = 0.05f;
            rc::DoorFitState th = shut_door();
            th.leaf_channel = channel_at(k);
            PlaceBelief pb;
            for (int i = 0; i < 4; ++i) b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);
            const float L0 = pb.L();
            for (int i = 0; i < 40; ++i) b.frame(pb, th, A0, kDoor, true, false, {}, i + 1);
            return pb.L() - L0;
        };
        const float d_shut = run(0), d_open = run(24);
        std::print("leaf_belief_lowers_miss_cost: dL over 40 misses: shut-leaf belief {:+.3f}, open-leaf belief {:+.3f}\n", d_shut, d_open);
        CHECK(d_open > d_shut + 1.0f);
        // a hit_rate_open of 1e-6 with P(open) = 1: finite ledger after a hit and a miss; a zero or one in the file is out of domain (= hit_rate)
        Bench b; b.cfg.exist_one_model = true; b.cfg.ricoh_birth_p_open = 1.0f; b.det.zed.hit_rate_open = 1e-6f;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        b.frame(pb, th, A0, kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);
        b.frame(pb, th, A0, kDoor, true, false, {}, 1);
        CHECK(std::isfinite(pb.ledger.sum()) and std::isfinite(pb.L()));
        const auto tmp = std::filesystem::temp_directory_path() / "t8b_detectors.csv";
        { std::ofstream f(tmp); f << "camera,param,value,n,source\nzed,hit_rate_open,0,5,x\nricoh,hit_rate_open,0.001,5,x\n"; }
        const DetectorTable t = load_detectors(tmp);
        CHECK(t.zed.hit_rate_open < 0.0f and t.ricoh.hit_rate_open == 0.001f);   // 0 refused (= hit_rate); 0.001 < false_alarm accepted
        std::filesystem::remove(tmp);
    }


    // ═══ Task 9: a side-on leaf and the LiDAR opening bear a door in its frame wall (spec §3.3, §3.6; flag on) ═══════════════════════
    // A low-LiDAR sweep standing at `org` reading the wall line of aperture `ap`: through (the return 1 m beyond the line) where the wall
    // coordinate a lies in [thr_lo, thr_hi], blocked (the return ON the line) elsewhere in the window; `none` = a sweep that saw nothing.
    const auto make_sweep = [](const rc::door::Aperture& ap, const Vec2f& org, float thr_lo, float thr_hi, bool none = false)
    {
        BpearlSweep sw; sw.room_fresh = true; sw.origin_room = Vec3f(org.x(), org.y(), 0.3f);
        if (none) return sw;
        for (float a = ap.s - 0.95f; a <= ap.s + ap.w + 0.95f; a += 0.01f)
        {
            const Vec2f X = ap.wall_O + a * ap.wall_u, d = (X - org).normalized();
            const bool thr = a >= thr_lo and a <= thr_hi;
            const Vec2f q = thr ? Vec2f(X + 1.0f * d) : X;
            sw.pts_room.emplace_back(q.x(), q.y(), 1.0f);
        }
        return sw;
    };
    const auto lid_of = [](const rc::door::Aperture& ap, const BpearlSweep& sw, float cf_curve_phi)
    {
        rc::door::RegisteredSweep rs; rs.origin = sw.origin_room; rs.pts = sw.pts_room;
        const std::pair<float, float> pt{cf_curve_phi, 1.0f};
        return LidarOpening{rc::door::opening_view_llr(ap, rs, 0.802144f, 0.00110819f, std::span<const std::pair<float, float>>(&pt, 1)),
                            Vec2f(sw.origin_room.x(), sw.origin_room.y())};
    };
    {   // an open door whose ZED reports NOTHING but whose span reads "through" gains L; the ZED alone loses it
        const std::vector<Vec2f> from{{1.0f, 1.0f}, {2.5f, 0.5f}, {-0.5f, 1.5f}, {3.5f, 2.0f}, {0.0f, -1.0f}, {2.0f, 2.5f}};
        const auto run = [&](bool with_lidar)
        {
            Bench b; b.cfg.exist_one_model = true; b.cfg.ricoh_birth_p_open = 0.0f; b.det.zed.hit_rate_open = 0.05f;
            rc::DoorFitState th = shut_door();
            PlaceBelief pb;
            b.frame(pb, th, from[0], kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);   // a first view with a hit: the door is real
            const float L0 = pb.L();
            for (std::size_t i = 0; i < from.size(); ++i)
            {
                std::optional<LidarOpening> lid;
                if (with_lidar)
                {
                    const BpearlSweep sw = make_sweep(th.aperture, from[i] , th.aperture.s + 0.05f, th.aperture.s + th.aperture.w - 0.05f);
                    lid = lid_of(th.aperture, sw, std::numbers::pi_v<float> / 2);   // the leaf stands open: P(open) = 1
                }
                b.frame(pb, th, from[i], kDoor, true, false, {}, static_cast<int>(i) + 1, std::nullopt, lid);   // the ZED reports nothing
            }
            return pb.L() - L0;
        };
        const float d_zed = run(false), d_lid = run(true);
        std::print("lidar_opening_supports_open_door: dL over 6 views: ZED misses alone {:+.3f}, with the LiDAR opening {:+.3f}\n", d_zed, d_lid);
        CHECK(d_lid > d_zed + 3.0f);
        CHECK(d_lid > 0.0f);   // an open door nobody can see is carried by the opening
    }
    {   // a candidate whose span reads solid wall loses L (P(open) = the birth prior 0.2); the ZED reports nothing after a first hit
        const std::vector<Vec2f> from{{1.0f, 1.0f}, {2.5f, 0.5f}, {-0.5f, 1.5f}, {3.5f, 2.0f}, {0.0f, -1.0f}, {2.0f, 2.5f}};
        const auto run = [&](bool with_lidar)
        {
            Bench b; b.cfg.exist_one_model = true;
            const rc::DoorFitState th = shut_door();
            PlaceBelief pb;
            b.frame(pb, th, from[0], kDoor, true, false, {{{1.0f, kWallY}, -1.0f, 0}}, 0);
            const float L0 = pb.L();
            const float phi = std::acos(1.0f - b.cfg.ricoh_birth_p_open);
            for (std::size_t i = 0; i < from.size(); ++i)
            {
                std::optional<LidarOpening> lid;
                if (with_lidar) lid = lid_of(th.aperture, make_sweep(th.aperture, from[i], 1e9f, 1e9f), phi);   // every bin blocked
                b.frame(pb, th, from[i], kDoor, true, false, {}, static_cast<int>(i) + 1, std::nullopt, lid);
            }
            return pb.L() - L0;
        };
        const float d0 = run(false), d1 = run(true);
        std::print("lidar_wall_refutes_phantom: dL over 6 views: without the LiDAR {:+.3f}, span reads wall {:+.3f}\n", d0, d1);
        CHECK(d1 < d0 - 0.5f);
    }
    {   // duplicate_lidar_not_credited: a candidate overlapping half of a live open door's span: through on the shared half, wall on its own half
        Bench b; b.cfg.exist_one_model = true;
        const rc::DoorFitState live = shut_door();
        rc::DoorFitState dup = live;
        dup.aperture.s += 0.4f;   // shifted 0.4 m along the wall
        const Vec2f org{1.0f, 1.0f};
        // through exactly over the live door's span, wall elsewhere
        const BpearlSweep sw = make_sweep(dup.aperture, org, live.aperture.s, live.aperture.s + live.aperture.w);
        const std::pair<float, float> pt{std::numbers::pi_v<float> / 2, 1.0f};
        rc::door::RegisteredSweep rs; rs.origin = sw.origin_room; rs.pts = sw.pts_room;
        const std::span<const std::pair<float, float>> oc(&pt, 1);
        const float whole = rc::door::opening_view_llr(dup.aperture, rs, 0.802144f, 0.00110819f, oc);
        const float c0 = live.aperture.s - dup.aperture.s;   // the live span in the candidate's own coordinate (wall_O is shared)
        const rc::door::OpeningClaim claim{live.aperture.s, live.aperture.s + live.aperture.w, 0.95f};
        const float shared = rc::door::opening_view_llr(dup.aperture, rs, 0.802144f, 0.00110819f, oc, std::span<const rc::door::OpeningClaim>(&claim, 1));
        std::print("duplicate_lidar_not_credited: whole-span term {:+.3f} (the shared half credits the duplicate), with the live door's bins released {:+.3f}\n", whole, shared);
        (void)c0; (void)b;
        CHECK(whole > 0.0f);
        CHECK(shared < 0.0f);
    }
    {   // live_doors_share_the_opening (final review 5): two BORN labels at one open hole each used to add the whole opening to their own ledger every view
        // (the strongest channel, ~6 nats a bin; the tracker births one label per hole, so the second is a copy of the first under another id: a mirror that
        // escaped). Now each holds the bins the other's span holds (Π(1 − r)): the pair's LiDAR credit over the same views is compared with one door's alone.
        const auto credit = [&](bool pair, std::vector<double>* each)
        {
            Rig r(false, true);
            r.core.set_costs(CostEstimator::logged_default());
            const rc::door::Aperture ap0 = typical_door_at({1.0f, kWallY}, 0.85f, 2.05f, kRoom).aperture;
            for (int v = 0; v < 8; ++v) r.look(stand(4.0f, 0.0f, 1.0f), {1.0f, kWallY + 0.01f}, {{1.0f, kWallY, 0.85f}});
            if (r.w.st.size() != 1) return std::pair{-99.0, 0};
            std::vector<std::uint64_t> ids{r.w.st.begin()->first};
            if (pair)
            {
                rc::DoorFitState dup = r.w.st.begin()->second;
                dup.node_name = "door_dup";
                r.w.st.emplace(5000, std::move(dup));
                ids.push_back(5000);
            }
            const auto lid_credit = [&](std::uint64_t id) { double c = 0.0; for (const auto& v : r.w.st.at(id).belief.ledger.views()) if (v.lid.n > 0) c += v.lid.sum / v.lid.n; return c; };
            std::vector<double> c0; for (const auto id : ids) c0.push_back(lid_credit(id));
            for (int v = 0; v < 40; ++v)
            {
                const Vec2f at{1.0f + 0.6f * std::cos(0.7f * float(v)), 1.0f + 0.4f * std::sin(0.5f * float(v))};
                r.step(input(++r.cycle, ++r.frame, at, {1.0f, 0.0f}, {}, 10.0, std::nullopt, {}, make_sweep(ap0, at, ap0.s + 0.05f, ap0.s + ap0.w - 0.05f)));
            }
            double total = 0.0;
            if (each) each->clear();
            for (std::size_t k = 0; k < ids.size(); ++k)
            {
                const double d = r.w.st.contains(ids[k]) ? lid_credit(ids[k]) - c0[k] : 0.0;
                total += d; if (each) each->push_back(d);
            }
            return std::pair{total, int(r.w.st.size())};
        };
        std::vector<double> each;
        const auto [one, n1] = credit(false, nullptr);
        const auto [two, n2] = credit(true, &each);
        std::print("live_doors_share_the_opening: LiDAR credit over 40 sweeps: one door {:+.2f} nats; two labels {:+.2f} nats in total ({:+.2f}, {:+.2f}), {} doors alive\n",
                   one, two, each.size() > 0 ? each[0] : 0.0, each.size() > 1 ? each[1] : 0.0, n2);
        CHECK(n1 == 1 and one > 0.0);
        CHECK(n2 >= 1 and two < 1.5 * one);   // not 2x: the pair shares one opening
    }
    {   // shut_door_lidar_neutral: a shut, born door (leaf belief: shut) whose span reads wall is no evidence either way over 30 views
        const std::vector<Vec2f> from{{1.0f, 1.0f}, {2.5f, 0.5f}, {-0.5f, 1.5f}, {3.5f, 2.0f}, {0.0f, -1.0f}, {2.0f, 2.5f}};
        Bench b; b.cfg.exist_one_model = true;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        b.frame(pb, th, from[0], kDoor, true, false, {}, 0);
        const float L0 = pb.L();
        for (int i = 0; i < 30; ++i)
        {
            const Vec2f at = from[static_cast<std::size_t>(i) % from.size()] + Vec2f(0.2f * float(i / 6), 0.0f);   // 30 views: every standpoint a new one
            const LidarOpening lid = lid_of(th.aperture, make_sweep(th.aperture, at, 1e9f, 1e9f), 0.0f);          // phi = 0: P(open) = 0
            pb.ledger.observe(at, th.aperture.centre_xy(), th.aperture.across_u(), 1.0f, 0.0f, 0);   // (only the LiDAR channel moves it below)
            b.frame(pb, th, at, kDoor, false, false, {}, i, std::nullopt, lid);   // no camera ran
        }
        std::print("shut_door_lidar_neutral: L {:+.4f} -> {:+.4f} over 30 views of wall\n", L0, pb.L());
        CHECK(std::abs(pb.L() - L0) < 0.05f);
    }
    {   // a LiDAR term is one trial per VIEW: ten sweeps from one standpoint are worth one
        Bench b; b.cfg.exist_one_model = true;
        const rc::DoorFitState th = shut_door();
        PlaceBelief pb;
        const BpearlSweep sw = make_sweep(th.aperture, {1.0f, 1.0f}, th.aperture.s + 0.05f, th.aperture.s + th.aperture.w - 0.05f);
        // ISOLATED (owner 12-13, #6): no camera runs, so the ledger holds the LiDAR channel alone. (With the ZED running and reporting nothing,
        // its misses in the same view grow with the view's frames under the view-rate model — a property of the ZED channel, tested in
        // test_door_view_rate — and this case is about the LiDAR's one trial per view.)
        pb.ledger.observe({1.0f, 1.0f}, th.aperture.centre_xy(), th.aperture.across_u(), 1.0f, 0.0f, 0);
        b.frame(pb, th, {1.0f, 1.0f}, kDoor, false, false, {}, 0, std::nullopt, lid_of(th.aperture, sw, std::numbers::pi_v<float> / 2));
        const float one = pb.ledger.sum();
        for (int i = 0; i < 9; ++i) b.frame(pb, th, {1.0f, 1.0f}, kDoor, false, false, {}, 0, std::nullopt, lid_of(th.aperture, sw, std::numbers::pi_v<float> / 2));
        std::print("lidar one trial per view: 1 sweep {:+.3f}, 10 sweeps from the same standpoint {:+.3f}\n", one, pb.ledger.sum());
        CHECK(one > 0.0f and std::abs(pb.ledger.sum() - one) < 1e-4f * std::max(1.0f, std::abs(one)));   // the LiDAR alone: ten identical sweeps of one view are that view's one trial, exactly
        // the ledger round-trips the LiDAR term (VL5) and flag-off ledgers keep their old format
        const auto parsed = ViewLedger::parse(pb.ledger.serialise(), false, true);
        CHECK(parsed.has_value() and pb.ledger.serialise().starts_with("VL5 "));
        CHECK(parsed.has_value() and parsed->views().size() == pb.ledger.views().size() and std::abs(parsed->views()[0].lid.sum - pb.ledger.views()[0].lid.sum) < 1e-3
              and parsed->views()[0].lid.n == pb.ledger.views()[0].lid.n);
        ViewLedger plain; plain.observe({0.f, 0.f}, {1.f, 0.f}, {1.f, 0.f}, 1.f, 0.f, 0);
        CHECK(plain.serialise().starts_with("VL3 "));
    }
    {   // leaf_born_is_born_as_itself (final review 12): a candidate born from a side-on leaf is seeded at ITS hypothesis' frame-wall aperture and leaf pose even when the BIRTH
        // frame reads face-on (the aperture mode wins that mask): the same run as above with the birth frame's leaf mask replaced by a face-on blob at the leaf's own
        // place (0.42 m from the aperture the hypothesis stands at) is still born on the hypothesis' aperture, not at the blob.
        const LeafDet leaf{{2.0f, kWallY}, {2.0f, 4.14f}};
        const auto hyps = rc::door::apertures_from_leaf(leaf.a, leaf.b, 2.1f, kRoom, wall_groups(kRoom, 0.1f), SizePrior{0.85f, 0.12f, 2.05f, 0.06f}, rc::door::RoomBand{0.2f, 0.1f});
        const auto best = std::ranges::max_element(hyps, [&](const auto& a, const auto& b2) { return a.aperture.centre_xy().x() < b2.aperture.centre_xy().x(); });
        const rc::door::Aperture ap = best->aperture;
        const Vec2f at{2.0f, 1.0f};
        // a leaf-born candidate stands (made from an earlier leaf frame: its theta is the hypothesis' frame-wall aperture and leaf pose); the birth frame reads FACE-ON
        // at the leaf's own place with the opening seen: the candidate is born on that frame.
        Rig r(false, true);
        r.look(at, {2.0f, 4.5f}, {});   // takes the room up
        DoorCore::Candidate c;
        c.key = ++r.core.next_candidate_key_; c.room = r.core.room_name(); c.xy = ap.centre_xy(); c.var = 0.04f;
        c.theta = typical_door_at(c.xy, 0.85f, 2.05f, kRoom); c.theta.aperture = ap; c.theta.leaf = best->leaf;
        c.width_meas = 0.85f; c.width_sd = 0.1f; c.size_resolved = true; c.leaf_born = true;
        r.core.candidates_.push_back(std::move(c));
        for (int i = 0; i < 3 and r.births.empty(); ++i)
            r.step(input(++r.cycle, ++r.frame, at, {2.0f, 4.5f}, {{2.0f, kWallY, 0.9f}}, 10.0, std::nullopt, {}, make_sweep(ap, {at.x(), at.y() + 0.05f * float(i)}, ap.s + 0.05f, ap.s + ap.w - 0.05f)));
        std::print("leaf_born_is_born_as_itself: born on the face-on frame: {} at x {:.3f} (the candidate's hypothesis aperture x {:.3f}; the blob stands at x 2.000)\n",
                   r.births.size(), r.births.empty() ? NAN : static_cast<float>(r.births.front().a), ap.centre_xy().x());
        CHECK(not r.births.empty());
        if (not r.births.empty()) CHECK(std::abs(r.births.front().a - ap.centre_xy().x()) < 0.2f);
    }
    {   // leaf_born_candidate_pays_its_measured_length (final review 6): a 0.4 m side-on leaf mask pays the size term on the MEASURED length 0.4 (against its own sd),
        // not on the length fused with the typical width (0.5 m: ~4 nats of free support). It needs at least the evidence a 0.4 m face-on candidate needs.
        Rig leaf(false, true), face(false, true);
        leaf.step(input(++leaf.cycle, ++leaf.frame, {2.0f, 1.0f}, {2.0f, 4.5f}, {}, 10.0, std::nullopt, {LeafDet{{2.0f, kWallY}, {2.0f, kWallY - 0.4f}}}));
        face.look({2.0f, 1.0f}, {2.0f, 4.5f}, {{2.0f, kWallY, 0.4f}});
        const auto leaf_c = std::ranges::find_if(leaf.core.candidates(), [](const auto& c) { return c.leaf_born; });
        CHECK(leaf_c != leaf.core.candidates().end() and not face.core.candidates().empty());
        if (leaf_c != leaf.core.candidates().end() and not face.core.candidates().empty())
        {
            const float sl = leaf_c->belief.prior.size, sf = face.core.candidates().front().belief.prior.size;
            std::print("leaf_born_candidate_pays_its_measured_length: leaf-born size term {:+.2f} (measured length {:.2f}, sd {:.3f}), 0.4 m face-on {:+.2f}\n", sl, leaf_c->width_meas, leaf_c->width_sd, sf);
            CHECK(std::abs(leaf_c->width_meas - 0.4f) < 0.05f);
            CHECK(sl <= sf + 0.05f);   // at least the evidence a face-on 0.4 m candidate needs (the leaf length is known more precisely, so it pays at least as much)
            CHECK(sl < -1.5f);
        }
    }
    {   // side_on_leaf_bears_door_in_frame_wall: a leaf mask + the opening seen at its hinge end, no known door: the door is born ON THE FRAME WALL
        std::vector<float> aperture_err;   // |door aperture centre - the winning hypothesis' centre|, from the birth cycle on
        const auto run = [&](bool opening, std::vector<rc::door::DoorDecision>* out_births, float* L_at_end)
        {
            Rig r(false, true);
            const LeafDet leaf{{2.0f, kWallY}, {2.0f, 4.14f}};
            // the hypotheses of this mask (what compute_mask_causes builds): which of them stands where
            const auto hyps = rc::door::apertures_from_leaf(leaf.a, leaf.b, 2.1f, kRoom, wall_groups(kRoom, 0.1f) , SizePrior{0.85f, 0.12f, 2.05f, 0.06f}, rc::door::RoomBand{0.2f, 0.1f});
            const auto best = std::ranges::max_element(hyps, [&](const auto& a, const auto& b2) { return a.aperture.centre_xy().x() < b2.aperture.centre_xy().x(); });
            const rc::door::Aperture ap = best->aperture;   // the hypothesis whose aperture is at x > 2 (the open side)
            const Vec2f at{2.0f, 1.0f};
            for (int i = 0; i < 80; ++i)
            {
                ++r.cycle; ++r.frame;
                const BpearlSweep sw = make_sweep(ap, {at.x(), at.y() + 0.05f * float(i % 3)}, ap.s + 0.05f, ap.s + ap.w - 0.05f, not opening);
                DoorCycleInput in = input(r.cycle, r.frame, at, {2.0f, 4.5f}, {}, 10.0, std::nullopt, {leaf}, opening ? std::optional<BpearlSweep>(sw) : std::optional<BpearlSweep>(make_sweep(ap, {at.x(), at.y()}, 1e9f, 1e9f)));
                r.step(std::move(in));
                if (opening and not r.births.empty() and not r.w.st.empty())
                    aperture_err.push_back((r.w.st.begin()->second.aperture.centre_xy() - ap.centre_xy()).norm());
            }
            if (out_births) *out_births = r.births;
            if (L_at_end) *L_at_end = r.w.st.empty() ? -99.f : r.w.st.begin()->second.belief.L();
            return r.w.st.size();
        };
        std::vector<rc::door::DoorDecision> births; float L = 0;
        const std::size_t n_open = run(true, &births, &L);
        std::print("side_on_leaf_bears_door_in_frame_wall: opening seen: {} door(s), {} birth(s) at", n_open, births.size());
        for (const auto& b : births) std::print(" ({:.2f},{:.2f})", b.a, b.b);
        std::print(", L {:+.2f}\n", L);
        CHECK(n_open >= 1 and not births.empty());
        for (const auto& b : births) CHECK(std::abs(b.b - 5.0f) < 0.25f);        // the frame wall (y = 5), not the leaf's plane (x = 2, y 4.1..5)
        if (not births.empty()) CHECK(std::abs(births.front().a - 2.425f) < 0.2f); // the side the opening was read on
        // a leaf-born door is CREATED AND INITIALISED at the hypothesis' aperture (the frame wall), on the birth cycle and 30 cycles later
        std::print("side_on_leaf aperture error from the birth cycle: first {:.3f} m, +30 cycles {:.3f} m, worst of the run {:.3f} m\n",
                   aperture_err.empty() ? -1.f : aperture_err.front(), aperture_err.size() > 30 ? aperture_err[30] : -1.f,
                   aperture_err.empty() ? -1.f : *std::ranges::max_element(aperture_err));
        CHECK(aperture_err.size() > 30 and aperture_err.front() < 0.05f and aperture_err[30] < 0.05f);
        std::vector<rc::door::DoorDecision> births_wall; float Lw = 0;
        const std::size_t n_wall = run(false, &births_wall, &Lw);
        std::print("side_on_leaf_bears_door_in_frame_wall: span reads solid wall: {} door(s), {} birth(s), L {:+.2f} (opening seen: {:+.2f})\n", n_wall, births_wall.size(), Lw, L);
        // solid wall: the ZED's own hit still counts (a door-class mask is a door-class mask: Task 8b), but the span reads against it; the opening is
        // what carries the door: its L is far above the one whose span reads wall
        CHECK(n_wall == 0 or L > Lw + 0.3f);
    }
    {   // corner_two_doors: open door A in wall 1 whose leaf hides door B's aperture in wall 2 (a corner). The leaf's two ends touch the two walls.
        const Vec2f ea{4.4f, kWallY}, eb{4.99f, 4.37f};
        const rc::door::RoomBand band{0.2f, 0.1f};
        const auto groups = wall_groups(kRoom, 0.1f);
        const auto hyps = rc::door::apertures_from_leaf(ea, eb, 2.1f, kRoom, groups, SizePrior{0.85f, 0.12f, 2.05f, 0.06f}, band);
        CHECK(hyps.size() == 4);
        // hypotheses 0,1: hinge at ea (wall 1, y = 5: A); 2,3: hinge at eb (wall 2, x = 5: B)
        const auto cluster = [&](bool a_open_seen)
        {
            Eigen::MatrixXd lw(1, static_cast<int>(hyps.size()));
            for (std::size_t h = 0; h < hyps.size(); ++h)
            {
                const auto& ap = hyps[h].aperture;
                double v = -std::log1p(std::exp(-hyps[h].log_w)) - std::log(10.0);
                if (a_open_seen)
                {   // the scan reads through along A's span on wall 1 (the hypothesis whose aperture lies toward -x of its hinge), solid on B's
                    const Vec2f org{3.0f, 1.0f};
                    const bool is_a = h < 2;
                    const bool thr = is_a and ap.centre_xy().x() < ea.x();
                    const BpearlSweep sw = make_sweep(ap, org, thr ? ap.s : 1e9f, thr ? ap.s + ap.w : 1e9f);
                    v += lid_of(ap, sw, std::numbers::pi_v<float> / 2).llr;
                }
                lw(0, static_cast<int>(h)) = v;
            }
            const std::vector<bool> excl(hyps.size(), false);
            const bool ex[4] = {false, false, false, false};
            const auto joints = rc::door::core::bf::k_best(lw, std::span<const bool>(ex, 4), 4);
            std::vector<double> w;
            double z = 0.0;
            for (const auto& j : joints) z += std::exp(j.log_w - joints.front().log_w);
            for (const auto& j : joints) w.push_back(std::exp(j.log_w - joints.front().log_w) / z);
            std::vector<int> who;
            for (const auto& j : joints) who.push_back(j.cause_of_mask[0]);
            return std::pair{w, who};
        };
        const auto [w_open, who_open] = cluster(true);
        const auto [w_none, who_none] = cluster(false);
        const double pA_open = [&] { double a = 0; for (std::size_t i = 0; i < w_open.size(); ++i) if (who_open[i] < 2) a += w_open[i]; return a; }();
        std::print("corner_two_doors: with A's opening in the sweep P(A leaf) {:.3f} (best joint {:.3f}); no opening visible: {} joint hypotheses, weights", pA_open, w_open.front(), w_none.size());
        for (const double w : w_none) std::print(" {:.3f}", w);
        std::print("\n");
        CHECK(pA_open > 0.8);
        int mid = 0; for (const double w : w_none) mid += (w > 0.2 and w < 0.8);
        CHECK(mid >= 2);
    }

    std::print("{}\n", fails == 0 ? "ALL PASS" : std::format("{} FAILURE(S)", fails));
    return fails == 0 ? 0 : 1;
}
