// test_door_recessed_shut.cpp — DR1 (B): a SHUT door whose leaf hangs BEHIND the wall line, seen squarely from 1.9 m, must read
// shut and gain existence evidence at the rate the measurement model gives a flush door.
//
// ★WHAT THE LIVE RUN SHOWED (toiletpilot1_D01 leg 2, door_16 = DOOR_2 seen from the bathroom). Webots' Door PROTO hangs the leaf
//  0.5·size.x + frameSize.x + doorThickness/2 = 0.125 m off the door's centre plane, on the far side for this face: with the 0.20 m
//  wall it stands ≈ 0.215 m beyond room_3's wall line (the LiDAR agrees: at phi = 0 the doorway's returns land 0.33 m past the
//  modelled leaf, ai2_log_phi.csv signed0 = −0.33, 623 hits, 0 explained). The belief's leaf depth d had its prior N(0, 0.115²)
//  (truth 1.9 σ out), and the LiDAR field scored every leaf angle with d CONDITIONED on that point estimate: its depth nuisance moves
//  the wall WITH the leaf, and the wall's own returns pin it. The only way left to put a leaf where the returns are was to open it:
//  phi 0.44 → 0.61 rad, σ 0.003 rad. The masks, fitted under that open leaf, pulled d to −0.154 (into the room); the field, given
//  d = −0.154, held phi = 0.61 — a fixed point of two conditionals, each overconfident. Downstream every existence channel read the
//  wrong door: the slanted leaf stands mostly beyond its own room-side face, so vis (and q, the ZED's P(detect)) fell to 0.09,
//  the fitted centre slid 0.22 m along the wall so the detections' association weights fell to ~0.05, and the fit explained only
//  half the mask (clutter 41–52 %, sup x 0.46). P(exists) went 0.38 → 0.54 in 25 s.
//
// ★THE MODEL (the fix): d is a state with a posterior; the leaf-angle field MARGINALISES it (the leaf's depth, relative to the
//  registered wall, on a grid weighted by N(d̂, σ_d²)) instead of conditioning on d̂.
//
// The scene is test_door_core_fit's: a 10 x 10 m room, the door in the top wall (y = 5), the robot squarely in front of it at
// R = 1.5, 1.9 and 2.5 m, swaying ±0.4 m along the wall (robot_x: new views), the ZED 1.2 m up looking +y, a low LiDAR at 0.35 m.
// The leaf is SHUT, 0.215 m beyond the wall line (y = 5.215); the control is the same door with the leaf on the line (y = 5.00).
// ★THE MASK IS WHERE THE REAL DETECTOR PUTS IT (review DR1 I-3): YOLO's door box and mask take the frame and a strip of wall with
//  the leaf — support on the jambs and the wall beside them (0.15 m each side, on the wall line y = 5.00), on the lintel (2.1-2.3 m,
//  on the wall line), on the leaf (at its own depth), and clutter (every 7th support point displaced ±0.30 m across the wall, as
//  depth bleed at the mask's edges does). The box spans the whole support.
// Bands (stated before the run, review round 1; the 0.8 x flush ratio of the first version is dropped — it had no model basis):
//   (1) every door is born and fitted (one instance, ai2_initialized), at every range;
//   (2) the recessed leaf reads shut at every range: phi_est <= 0.20 rad after 60 cycles (the flush band of test_door_core_fit is 0.35);
//   (3) the leaf depth is where the model's own posterior says it should be. For a linear-Gaussian measurement of d with prior
//       N(0, s0²) (s0 = params().recess_prior_std) and posterior sd sN, the posterior mean is K·d_true + noise with K = 1 − sN²/s0²
//       and the noise's sd sqrt(K)·sN (Var of the shrunk sample mean). Band: |d − K·d_true| <= 2·sqrt(K)·sN, for the recessed door
//       (d_true 0.215) and the flush one (d_true 0). A model that ignored the data (K = 0) must then sit at 0 ± 0; one that over-
//       states its information (sN small, d̂ not moved) fails it.
//   (4) existence: L_evidence > 0 and P(exists) >= 0.6 (the live acceptance's bar for door_16) for both doors at every range.
//   (5) re-review I-3a, PAIRED (stated before its run): the band (3) cannot tell learning from the prior, so at each range the same
//       scene with the leaf moved 0.215 m must move the posterior the right way: Δ = d_recessed − d_flush > 0. Its significance is
//       the model's own: z = Δ / sqrt(sN_rec² + sN_flush²) (printed), next to the z the model itself predicts from its shrinkage,
//       z_model = K_rec·0.215 / sqrt(sN_rec² + sN_flush²). Only Δ > 0 is checked; with K ≈ 0.2–0.3 the model predicts z well below 2,
//       so no significance level is asserted — the print says how far the data is from it.
#include <algorithm>
#include <chrono>
#include <tuple>
#include <clocale>
#include <cmath>
#include <print>
#include <string>
#include <unordered_map>
#include <vector>
#include "../src/core/door_core.h"

using namespace rc::door::core;

static int fails = 0;
#define CHECK(c) do { if (not (c)) { ++fails; std::print("FAIL {}:{}: {}\n", __FILE__, __LINE__, #c); } } while (0)

struct FitWorld final : TrackerWorld
{
    DoorCore* core = nullptr;
    rc::DoorConfig cfg;
    std::uint64_t room = 7;
    std::vector<Vec2f> polygon{{-5.f, -5.f}, {5.f, -5.f}, {5.f, 5.f}, {-5.f, 5.f}};
    mutable std::unordered_map<std::uint64_t, rc::DoorFitState> st;
    std::uint64_t next_id = 1000;

    std::uint64_t room_id() const override { return room; }
    std::vector<Vec2f> room_polygon() const override { return polygon; }
    std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> fit_states() const override
    {
        std::vector<std::pair<std::uint64_t, rc::DoorFitState*>> v;
        for (auto& [id, s] : st) v.emplace_back(id, &s);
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
        core->fit().init_instance(f, id, "door_" + std::to_string(st.size() + 1), s);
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
        return v;
    }
    rc::DoorFitState* begin_fit(std::uint64_t id) override
    { const auto it = st.find(id); return it == st.end() ? nullptr : &it->second; }
    void after_fit(std::uint64_t, const DoorObservation&, float) override {}
    void remove_door(std::uint64_t id, float) override { st.erase(id); }
};

constexpr float kDoorX = 1.0f, kWallY = 5.0f;
// The robot sways ±0.4 m along the wall (bearing to the door ≤ 12°), as a robot at its vantage does: new views, so the leaf's depth
// is observable (one parked view cannot tell a shared across offset from the pose chain's common mode).
static float robot_x(std::uint64_t cycle) { return kDoorX + 0.4f * std::sin(2.0f * 3.14159265f * static_cast<float>(cycle) / 40.0f); }

static Mat4d translation(double x, double y, double z)
{
    Mat4d T = Mat4d::Identity();
    T(0, 3) = x; T(1, 3) = y; T(2, 3) = z;
    return T;
}

// One cycle: the ZED mask on the leaf face (its depth `leaf_d` beyond the wall line), the low LiDAR stopping on the wall beside the
// doorway and on the shut leaf inside it.
static DoorCycleInput cycle_input(std::uint64_t cycle, float leaf_d, float range)
{
    const float kRobotY = kWallY - range;
    DoorCycleInput in;
    in.cycle = cycle;
    in.t_steady_ns = static_cast<std::int64_t>(cycle) * 100'000'000;   // 10 Hz
    in.t_wall_ms = 1'700'000'000'000 + static_cast<std::int64_t>(cycle) * 100;
    in.robot.present = true;
    in.robot.room_T_body = translation(robot_x(cycle), kRobotY, 0.0);
    in.robot.body_T_zed = translation(0.0, 0.0, 1.2);
    in.camera.present = true;
    in.camera.width = 1280; in.camera.height = 720; in.camera.focal_x = 700.f; in.camera.focal_y = 700.f;

    const float leaf_y = kWallY + leaf_d;
    MaskPacket p;
    p.valid = true;
    p.frame_id = static_cast<int>(cycle);
    p.timestamp_ms = 1000 + cycle;
    int k = 0;
    const auto push = [&](float x, float y, float z)
    {
        // clutter: every 7th point displaced across the wall (depth bleed at the mask's edges), deterministic
        const float bleed = (k % 7 == 3) ? 0.30f * static_cast<float>(((k / 7) % 3) - 1) : 0.0f;
        const float jitter = 0.004f * static_cast<float>(((k * 7) % 5) - 2);   // ±8 mm
        p.support_points.emplace_back(x, y + jitter + bleed, z);
        ++k;
    };
    for (int i = 0; i <= 20; ++i)   // the leaf, at its own depth
        for (int j = 0; j <= 21; ++j)
            push(kDoorX - 0.5f + 0.05f * static_cast<float>(i), leaf_y, 0.1f * static_cast<float>(j));
    for (const float x0 : {kDoorX - 0.65f, kDoorX + 0.5f})   // the jambs and the wall beside them, on the wall line
        for (int i = 0; i <= 3; ++i)
            for (int j = 0; j <= 23; ++j)
                push(x0 + 0.05f * static_cast<float>(i), kWallY, 0.1f * static_cast<float>(j));
    for (int i = 0; i <= 20; ++i)   // the lintel
        for (const float z : {2.15f, 2.25f})
            push(kDoorX - 0.5f + 0.05f * static_cast<float>(i), kWallY, z);
    MaskSlice s;
    s.label = "door"; s.class_id = 1000.f; s.confidence = 0.9f;
    s.centroid = {kDoorX, 0.5f * (kWallY + leaf_y), 1.1f}; s.bbox_min = {kDoorX - 0.65f, kWallY - 0.30f, 0.0f};
    s.bbox_max = {kDoorX + 0.65f, leaf_y + 0.30f, 2.3f};
    s.support_begin = 0; s.support_end = p.support_points.size();
    s.trunc_frac = 0.0f; s.range = leaf_y - kRobotY; s.centroid_radius = 0.1f; s.source = 0; s.has_depth = true;
    p.slices.push_back(s);
    in.masks = std::move(p);

    BpearlSweep b;
    b.room_fresh = true;
    b.origin_room = {robot_x(cycle), kRobotY, 0.35f};
    for (int k = 0; k <= 80; ++k)
    {
        const float x = kDoorX - 2.0f + 0.05f * static_cast<float>(k);
        const bool in_aperture = x > kDoorX - 0.48f and x < kDoorX + 0.48f;
        for (const float z : {0.4f, 0.8f})
            b.pts_room.emplace_back(x, in_aperture ? leaf_y : kWallY, z);   // the shut leaf inside the doorway, the wall beside it
    }
    in.bpearl = std::move(b);
    return in;
}

struct Result
{
    bool fitted = false;
    float phi = NAN, phi_sd = NAN, d = NAN, d_sd = NAN, d_sd0 = NAN, L_ev = NAN, p = NAN, p_prior = NAN, ap_cx = NAN;
};

static Result run(float leaf_d, float range, int cycles)
{
    DoorCoreConfig cfg;
    FitWorld w;
    w.cfg = cfg.door;
    DoorCore core(cfg);
    w.core = &core;
    core.connect(&w, {.decision = {}, .diag = {}});
    for (int c = 1; c <= cycles; ++c)
        (void)core.step(cycle_input(static_cast<std::uint64_t>(c), leaf_d, range));
    Result r;
    if (w.st.size() == 1)
    {
        const auto& f = w.st.begin()->second;
        r.fitted = f.ai2_initialized;
        r.phi = f.phi_est; r.phi_sd = f.phi_sigma;
        r.d = f.ai2_belief.recess(); r.d_sd = f.ai2_belief.recess_sd(); r.d_sd0 = f.ai2_belief.params().recess_prior_std;
        r.L_ev = f.belief.L_evidence(); r.p = f.belief.p();
        r.p_prior = 1.0f / (1.0f + std::exp(-f.belief.prior.total()));
        r.ap_cx = f.model.state().ap_cx;
    }
    else
        std::print("  {} instances (expected 1)\n", w.st.size());
    w.core = nullptr;
    return r;
}

// Band (3): |d − K·d_true| <= 2·sqrt(K)·sN, K = 1 − sN²/s0².
static bool depth_in_band(const Result& r, float d_true, float& centre, float& half)
{
    const float K = std::clamp(1.0f - (r.d_sd * r.d_sd) / (r.d_sd0 * r.d_sd0), 0.0f, 1.0f);
    centre = K * d_true;
    half = 2.0f * std::sqrt(K) * r.d_sd;
    return std::fabs(r.d - centre) <= half;
}

int main()
{
    if (std::setlocale(LC_ALL, "es_ES.UTF-8") == nullptr) std::setlocale(LC_ALL, "");
    constexpr int kCycles = 60;
    for (const float range : {1.5f, 1.9f, 2.5f})
    {
        const Result flush = run(0.0f, range, kCycles);
        const Result rec = run(0.215f, range, kCycles);
        for (const auto& [nm, r, dt] : {std::tuple{"flush   ", flush, 0.0f}, std::tuple{"recessed", rec, 0.215f}})
        {
            float c = NAN, h = NAN;
            const bool in_band = r.fitted and depth_in_band(r, dt, c, h);
            std::print("R {:.1f} {}: fitted {} phi {:.3f} (σ {:.3f}) d {:+.3f} (σ {:.3f}, prior σ {:.3f}; band {:+.3f} ± {:.3f}) ap_cx {:.3f} | "
                       "L_ev {:+.3f} P {:.3f} (prior {:.3f})\n",
                       range, nm, r.fitted, r.phi, r.phi_sd, r.d, r.d_sd, r.d_sd0, c, h, r.ap_cx, r.L_ev, r.p, r.p_prior);
            // (1)
            CHECK(r.fitted);
            // (3)
            CHECK(in_band);
            // (4)
            CHECK(r.L_ev > 0.0f);
            CHECK(r.p >= 0.6f);
        }
        // (2)
        CHECK(rec.phi <= 0.20f);
        // (5)
        {
            const float delta = rec.d - flush.d;
            const float sd = std::sqrt(rec.d_sd * rec.d_sd + flush.d_sd * flush.d_sd);
            const float K = std::clamp(1.0f - (rec.d_sd * rec.d_sd) / (rec.d_sd0 * rec.d_sd0), 0.0f, 1.0f);
            std::print("R {:.1f} paired: Δd = {:+.3f} (sd {:.3f}) z {:.2f}  | model-predicted Δ {:+.3f}, z {:.2f}\n",
                       range, delta, sd, delta / sd, K * 0.215f, K * 0.215f / sd);
            CHECK(delta > 0.0f);
        }
    }
    if (fails == 0) std::print("test_door_recessed_shut: ALL PASS\n");
    else std::print("test_door_recessed_shut: {} FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
