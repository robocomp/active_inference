// motion_weight_test — BB2: the binary moving-frame gate (confirm_only / frame_admissible, AI2MovingUpdateCenterRadius = 0.35)
// replaced by the fresh ego-motion common-mode (countable_motion.h) in the update AND in the birth weight. Synthetic acceptance.
//
// THE WORLD (the truth is not the model's prior). A low bed (BED_1 as measured, g1x_aba_bed_1: 1.766 wide × 2.11 deep × 0.72
// blanket top; the bed prior is 1.75 × 2.10 × 0.65 ± 0.10) and a chair (0.52 × 0.47 × 0.88 box; prior 0.50 × 0.465 × 0.905), both
// plain boxes, at a random pose per seed (yaw ~ N(0, 3°) about the room axis, the class alignment prior). A ZED-like camera at
// 0.945 m (BB1's calibrated geometry), level, 110° × 70° FOV, 10 Hz. What the camera sees: every box-surface sample (4 cm grid) that
// faces the camera and projects inside the FOV; truncation = the pixel-area share of the mask on the image border (the retina's
// definition at 1280 × 720); the mask centroid (pixel-area weighted), its mean depth Z, and the retina's interaction-matrix speed
// motion_dotd = Z·‖L(xn, yn, Z)·ξ‖ (common/motion_corruption, the producer's own code) from the camera's true twist.
//
// THE ERRORS DRAWN (physics, not the model's form):
//  - per point: isotropic N(0, σ_n²), σ_n = 0.02 m; the frame's per-point R = σ_n² (the model is told it);
//  - per frame, shared: the camera boundary error, a shift N(0, b²) per axis, b = kZedYoloBoundaryStdM, and a turn N(0, 0.03²) about
//    the object — the static sig2_cam the model stages (ρ = 0: a new draw each frame, as staged);
//  - per frame, ego-motion: the image was exposed at t + δ but registered with the pose at t, δ ~ N(0, τ²). The whole cloud is then
//    moved RIGIDLY by C(t)·Δ(δ)⁻¹·C(t)⁻¹, Δ the camera's own motion over δ (v·δ forward, ω·δ turn). This is NOT the model's
//    MotionCm form (gain · max(dotd, v + lever·ω) · √periphery); NEES says whether the model covers it. τ is unmeasured (step 0,
//    Step 5: tau_cam_s NOT MEASURED; rt_lag_s, stamp alignment, 5-95 % −0.043..+0.034 s ⇒ ~0.025 s std). Graded at τ = 0.025 s;
//    τ = 0 (no timing error) and τ = 0.10 s (the MotionCmPosGain read as a lag) are printed, not graded.
//
// THE ROUTES (bedpilot2 P01/P02 gt_error.csv, the bedroom windows, read in task-BB2-report.md):
//  (A) DRIVE-AND-TURN, from P01's room latch (BB1 §3.3: 1.14 m short of the foot face, 0.43 m off the bed's axis — the first frame
//      that may give birth evidence): driving at the logged 0.55 m/s, decelerating as logged (0.55, 0.55, 0.50, 0.30, 0.11, 0.05 m/s
//      at 0.27 s steps), then turning away at the logged rates (−0.08 … −0.90 rad/s) — the door-close turn that starved P01/P02.
//      The chair stands 1.6 m ahead and 1 m to the side of the route (route A seeds no birth for it without moving frames either).
//  (B) FAST SPIN: parked (bed 3.0 m, chair 1.6 m from the object), a full turn at the logged peak 0.94 rad/s, so the object crosses
//      the image edge to edge, centre included. Route B grades the update only: the belief is seeded on the first view.
// Seeds: the harness does not model the engine's birth-seed placement, so the belief is seeded at the truth plus a draw from the
// model's own position prior (prior_pos_std), the class prior sizes and the room axis — the seed error is what P0 states.
//
// THE ENGINES compared on the same draws:
//  NEW   (BB2)    every untruncated frame updates with fresh_cam = the MotionCm common-mode; birth weight s/(s + σ²_mot).
//  OLD   (BASE)   moving (v > 0.05 or ω > 0.10 or dotd > 0.05) and radius > 0.35 ⇒ predict-only and birth evidence 0; the frames
//                 it admits carry the same MotionCm common-mode (BASE's update path).
//  NOMOT (control) every untruncated frame updates, fresh_cam = 0 — what the motion variance protects against.
// Birth: rc::InstanceTracker (BirthFrames 8, the bed's gates), evidence per look = rc::birth::evidence(conf 0.8, Z, weight); the
// residual-grid fusion, the plausibility and the look ACF are off (each only multiplies; a stricter birth than live).
//
// ACCEPTANCE (stated before running; N = 100 seeds):
//  (1) route A, τ = 0.025: NEW births the bed in ≥ 95 of 100 seeds, from moving frames only (every frame of route A moves). OLD's
//      count printed (BB1: P01/P02 never born).
//  (2) route A and B, τ = 0.025, bed and chair: NEW's per-DOF NEES (cx, cy, yaw) at the end ≤ the 99 % upper bound of the mean of N
//      χ²₁ (Wilson–Hilferty). Under-confidence (NEES < 1) is reported, not failed.
//  (3) route B, τ = 0.025: NEW's position NEES ≤ the same bound (a fast spin gives no confident-wrong pose). NOMOT printed beside it.
// Cost printed: camera updates per run (NEW vs OLD) and the mean update time.
// Run: ./motion_weight_test   (--quick: 20 seeds)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "countable_latent_inputs.h"
#include "countable_motion.h"
#include "instance_tracker/instance_tracker.h"
#include "instance_tracker/birth_evidence.h"
#include "motion_corruption/motion_corruption.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace
{
constexpr float kCamZ = 0.945f;
const float kTanX = std::tan(55.0f * float(M_PI) / 180.0f), kTanY = std::tan(35.0f * float(M_PI) / 180.0f);
constexpr float kSigmaN = 0.02f, kYawCm = 0.03f, kDt = 0.1f, kConf = 0.8f;
constexpr int kMaxPts = 500;

enum class Engine { NEW, OLD, NOMOT };
const char* name(Engine e) { return e == Engine::NEW ? "NEW" : e == Engine::OLD ? "OLD" : "NOMOT"; }

struct Box { Eigen::Vector2f c; float yaw, w, h, H; };          // w along the yaw axis, h across it
struct Cls { const char* tag; float w, h, H; float pw, ph, pH, pw_std, ph_std, pH_std; };
const Cls kBed  {"bed",   1.766f, 2.11f, 0.72f, 1.75f, 2.10f, 0.65f, 0.20f, 0.20f, 0.10f};
const Cls kChair{"chair", 0.52f, 0.47f, 0.88f, 0.50f, 0.465f, 0.905f, 0.029f, 0.026f, 0.089f};

struct Sample { Eigen::Vector3f p, n; };
std::vector<Sample> surface(const Box& b)
{
    std::vector<Sample> s;
    const Eigen::Vector2f u(std::cos(b.yaw), std::sin(b.yaw)), v(-std::sin(b.yaw), std::cos(b.yaw));
    constexpr float d = 0.04f;
    const auto put = [&](const Eigen::Vector2f& xy, float z, const Eigen::Vector3f& n) { s.push_back({{xy.x(), xy.y(), z}, n}); };
    for (float a = -0.5f * b.w + 0.5f * d; a < 0.5f * b.w; a += d)
        for (float c = -0.5f * b.h + 0.5f * d; c < 0.5f * b.h; c += d)
            put(b.c + a * u + c * v, b.H, {0, 0, 1});
    for (float z = 0.5f * d; z < b.H; z += d)
    {
        for (float a = -0.5f * b.w + 0.5f * d; a < 0.5f * b.w; a += d)
        {
            put(b.c + a * u + 0.5f * b.h * v, z, {v.x(), v.y(), 0});
            put(b.c + a * u - 0.5f * b.h * v, z, {-v.x(), -v.y(), 0});
        }
        for (float c = -0.5f * b.h + 0.5f * d; c < 0.5f * b.h; c += d)
        {
            put(b.c + 0.5f * b.w * u + c * v, z, {u.x(), u.y(), 0});
            put(b.c - 0.5f * b.w * u + c * v, z, {-u.x(), -u.y(), 0});
        }
    }
    return s;
}

struct Pose { float x, y, th, v, om; };   // camera (≡ robot) position, heading, forward speed, yaw rate (CCW +)

struct Obs
{
    bool ok = false;
    std::vector<Eigen::Vector3f> pts;
    float xn = 0, yn = 0, Z = 0, radius = 0, trunc = 0, dotd = 0, clipped = 0;
    Eigen::Vector2f centroid = Eigen::Vector2f::Zero();
};

// A 2-D rigid transform about the world: p' = C Δ⁻¹ C⁻¹ p, Δ = (forward v·δ, turn ω·δ) in the camera frame.
Eigen::Vector3f timing_error(const Eigen::Vector3f& p, const Pose& c, float delta)
{
    const float a = c.om * delta, s = c.v * delta;
    // C⁻¹ p: camera-frame planar coords (forward f, left l)
    const float dx = p.x() - c.x, dy = p.y() - c.y;
    const float f = std::cos(c.th) * dx + std::sin(c.th) * dy, l = -std::sin(c.th) * dx + std::cos(c.th) * dy;
    // Δ⁻¹: undo a forward move s then a turn a  (Δ = T(s,0)·R(a))
    const float f1 = f - s, l1 = l;
    const float f2 = std::cos(a) * f1 + std::sin(a) * l1, l2 = -std::sin(a) * f1 + std::cos(a) * l1;
    return {c.x + std::cos(c.th) * f2 - std::sin(c.th) * l2, c.y + std::sin(c.th) * f2 + std::cos(c.th) * l2, p.z()};
}

Obs observe(const Box& b, const std::vector<Sample>& surf, const Pose& c, float tau, std::mt19937_64& rng)
{
    Obs o;
    const Eigen::Vector3f cam(c.x, c.y, kCamZ);
    const Eigen::Vector2f fw(std::cos(c.th), std::sin(c.th)), rt(std::sin(c.th), -std::cos(c.th));
    const float bx = 2.0f * kTanX / 1280.0f, by = 2.0f * kTanY / 720.0f;   // one pixel, normalised
    double wsum = 0, wb = 0, sx = 0, sy = 0, sz = 0, wclip = 0;
    std::vector<Eigen::Vector3f> in;
    for (const auto& sm : surf)
    {
        if (sm.n.dot(cam - sm.p) <= 0.0f) continue;              // back-facing (a box is convex: no other self-occlusion)
        const Eigen::Vector3f d = sm.p - cam;
        const float Z = d.head<2>().dot(fw);
        if (Z < 0.2f) continue;
        const float xn = d.head<2>().dot(rt) / Z, yn = -d.z() / Z;
        if (std::abs(xn) > kTanX or std::abs(yn) > kTanY) { wclip += 1.0 / (double(Z) * Z); continue; }
        const double w = 1.0 / (double(Z) * Z);                    // pixel area of a fixed world patch ∝ 1/Z²
        wsum += w; sx += w * xn; sy += w * yn; sz += w * Z;
        if (std::abs(xn) > kTanX - bx or std::abs(yn) > kTanY - by) wb += w;
        in.push_back(sm.p);
    }
    if (in.size() < 30) return o;                                  // harness: too few pixels for a detection
    o.ok = true;
    o.xn = float(sx / wsum); o.yn = float(sy / wsum); o.Z = float(sz / wsum);
    o.radius = std::hypot(o.xn, o.yn); o.trunc = float(wb / wsum);
    o.clipped = float(wclip / (wclip + wsum));
    rc::motion::Twist tw; tw.v = Eigen::Vector3f(0, 0, c.v); tw.w = Eigen::Vector3f(0, -c.om, 0);   // optical frame (y down)
    o.dotd = rc::motion::mask_corruption(tw, o.xn, o.yn, o.Z, {}).dot_d;
    // errors: per point, the static boundary error (shift + turn about the TRUE centre), the pose-timing error (rigid)
    std::normal_distribution<float> N01(0.0f, 1.0f);
    const float bs = rc::kZedYoloBoundaryStdM;
    const Eigen::Vector2f shift(bs * N01(rng), bs * N01(rng));
    const float turn = kYawCm * N01(rng), delta = tau * N01(rng);
    std::shuffle(in.begin(), in.end(), rng);
    if (in.size() > std::size_t(kMaxPts)) in.resize(kMaxPts);
    const float ct = std::cos(turn), st = std::sin(turn);
    Eigen::Vector2f cen = Eigen::Vector2f::Zero();
    for (const auto& p : in)
    {
        const Eigen::Vector2f a = p.head<2>() - b.c;
        Eigen::Vector3f q(b.c.x() + ct * a.x() - st * a.y() + shift.x(), b.c.y() + st * a.x() + ct * a.y() + shift.y(), p.z());
        q = timing_error(q, c, delta);
        q += kSigmaN * Eigen::Vector3f(N01(rng), N01(rng), N01(rng));
        o.pts.push_back(q);
        cen += q.head<2>();
    }
    o.centroid = cen / float(o.pts.size());
    return o;
}

// ── routes ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// Piecewise-constant logged profiles at 0.27 s (bedpilot2 P01 gt_error.csv, 531.6–535.7), resampled at the 10 Hz frame rate.
std::vector<Pose> route_drive_turn(const Box& bed)
{
    const std::array<float, 6> v_log{0.55f, 0.55f, 0.50f, 0.30f, 0.11f, 0.05f};
    const std::array<float, 8> w_log{-0.08f, -0.37f, -0.63f, -0.79f, -0.80f, -0.76f, -0.90f, -0.84f};
    // start 2.6 m from the bed's foot face centre, looking at it; the foot is the −v face (h across the yaw axis)
    const Eigen::Vector2f v(-std::sin(bed.yaw), std::cos(bed.yaw));
    const Eigen::Vector2f foot = bed.c - 0.5f * bed.h * v;
    // P01 at the room latch (BB1 §3.3): 1.14 m short of the foot face, 0.43 m to the side of the bed's axis, heading along it
    const Eigen::Vector2f u(std::cos(bed.yaw), std::sin(bed.yaw));
    const Eigen::Vector2f p0 = foot - 1.14f * v + 0.43f * u;
    Pose p{p0.x(), p0.y(), std::atan2(v.y(), v.x()), 0, 0};
    std::vector<Pose> out;
    const int n_v = int(v_log.size() * 2.7f), n_w = int(w_log.size() * 2.7f);
    for (int k = 0; k < n_v + n_w; ++k)
    {
        if (k < n_v) { p.v = v_log[std::min<std::size_t>(v_log.size() - 1, std::size_t(k / 2.7f))]; p.om = 0.0f; }
        else         { p.v = 0.0f; p.om = w_log[std::min<std::size_t>(w_log.size() - 1, std::size_t((k - n_v) / 2.7f))]; }
        out.push_back(p);
        p.x += p.v * kDt * std::cos(p.th); p.y += p.v * kDt * std::sin(p.th); p.th += p.om * kDt;
    }
    return out;
}
std::vector<Pose> route_spin(const Box& obj, float standoff, float phase)
{
    const Eigen::Vector2f at = obj.c + standoff * Eigen::Vector2f(std::cos(phase), std::sin(phase));
    Pose p{at.x(), at.y(), phase + float(M_PI) + 1.2f, 0.0f, -0.94f};   // starts with the object ~1.2 rad to its left
    std::vector<Pose> out;
    for (int k = 0; k < int(2.0f * float(M_PI) / (0.94f * kDt)); ++k) { out.push_back(p); p.th += p.om * kDt; }
    return out;
}

// ── the engines ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
const rc::motion_cm::Gains kGains{};   // MotionCm 0.10/0.20/0.12, lever 2.0, periph_ref 0.50 (bed/chair configs)
rc::motion_cm::Vars model_vars(const Obs& o, const Pose& c)
{
    return rc::motion_cm::common_mode_vars({o.dotd, o.radius, std::abs(c.v), std::abs(c.om)}, kGains);
}
bool old_gated(const Obs& o, const Pose& c)
{
    const bool moving = std::abs(c.v) > 0.05f or std::abs(c.om) > 0.10f or std::abs(o.dotd) > 0.05f;
    return moving and o.radius > 0.35f;
}
float frame_w(Engine e, const Obs& o, const Pose& c)
{
    if (o.trunc > 0.10f) return 0.0f;
    if (e == Engine::OLD) return old_gated(o, c) ? 0.0f : 1.0f;
    if (e == Engine::NOMOT) return 1.0f;
    const auto m = model_vars(o, c);
    return rc::motion_cm::frame_information_fraction(rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM, m.pos);
}

CountableBeliefParams params(const Cls& k)
{
    CountableBeliefParams p;
    p.sigma_base_m = kSigmaN; p.model_sigma_m = 0.0f;
    p.prior_footprint_m = k.pw; p.prior_footprint_std = k.pw_std; p.prior_depth_m = k.ph; p.prior_depth_std = k.ph_std;
    p.prior_height_m = k.pH; p.prior_height_std = k.pH_std;
    p.plaus_height_min = 0.3f; p.plaus_height_soft = 0.08f;
    p.depth_unobs_precision = 0.0f;
    p.clutter_frac = 0.0f; p.wall_explain_frac = 0.0f;
    p.persistent = true;
    return p;
}

CountableFrame make_frame(const Obs& o, const Pose& c, Engine e)
{
    CountableFrame f;
    f.points = o.pts;
    f.R.assign(f.points.size(), kSigmaN * kSigmaN);
    std::vector<float> zs; for (const auto& p : f.points) zs.push_back(p.z());
    std::ranges::sort(zs); f.z_top_obs = zs[std::size_t(0.97 * double(zs.size() - 1))];
    f.wall.ok = false;
    f.sigma_pose = Eigen::Vector3d(1e-10, 1e-10, 0.0).asDiagonal();
    f.robot_xy = Eigen::Vector2f(c.x, c.y); f.camera_xy = f.robot_xy;
    f.dt_s = kDt;
    rc::LatentView v;
    v.range_m = o.Z;
    if (e != Engine::NOMOT)   // OLD: the frames its gate admits carry the same MotionCm common-mode (BASE)
    {
        const auto m = model_vars(o, c);
        v.mot_pos_var = m.pos; v.mot_size_var = m.size; v.mot_yaw_var = m.yaw;
    }
    const auto li = rc::persistent_latent_inputs({0.03f, 0.02f, kYawCm}, v);
    f.sig2_cam = li.sig2_cam; f.sig2_L = li.sig2_L; f.fresh_cam = li.fresh; f.fresh_L = li.fresh;
    return f;
}

struct RunOut
{
    bool born = false; int birth_frame = -1, updates = 0, frames = 0;
    std::array<double, 6> nees{};   // cx, cy, H, w, h, yaw (relabelled to the truth's quarter)
    double upd_us = 0.0;
};

// Route → birth (tracker) → updates. The belief is seeded at the birth frame's cloud centroid with the class prior sizes and the
// room axis (yaw 0); the truth's yaw is ~N(0, 3°) about the room axis.
bool g_trace = false;
RunOut run(const Cls& k, const Box& truth, const std::vector<Pose>& route, float tau, Engine e, std::uint64_t seed,
           bool birth_needed)
{
    std::mt19937_64 rng(seed);
    const auto surf = surface(truth);
    RunOut r;
    rc::TrackerParams tp; tp.gate_fallback_m = 1.0f; tp.detection_noise_m = 0.6f; tp.birth_frames = 8.0f;
    tp.birth_min_sep_m = 1.2f; tp.birth_match_m = 0.6f;
    rc::InstanceTracker tracker; tracker.set_params(tp);
    const rc::birth::Detectability det{0.50f, 2.5f, 2.0f};
    std::optional<CountableBelief> b;
    for (std::size_t i = 0; i < route.size(); ++i)
    {
        const auto o = observe(truth, surf, route[i], tau, rng);
        if (not o.ok) { if (b) b->predict(kDt); continue; }
        ++r.frames;
        const float w = frame_w(e, o, route[i]);
        if (g_trace and e == Engine::NEW)
            std::printf("  trace %s k=%zu v=%.2f om=%.2f Z=%.2f xn=%.2f yn=%.2f r=%.3f trunc=%.3f dotd=%.2f w_new=%.3f old_gated=%d\n",
                        k.tag, i, route[i].v, route[i].om, o.Z, o.xn, o.yn, o.radius, o.trunc, o.dotd, w, int(old_gated(o, route[i])));
        if (not b)
        {
            rc::DetectionView dv; dv.xy = o.centroid; dv.slice_index = 0;
            dv.birth_evidence = birth_needed ? rc::birth::evidence({kConf, o.Z}, det, true, w) : 1e6f;
            const auto res = tracker.update({}, {dv}, false);
            if (res.births.empty()) continue;
            r.born = true; r.birth_frame = int(i);
            {   // seeded from the model's own position prior about the truth (prior_pos_std), class prior sizes, the room axis: the
                // harness does not model the engine's birth-seed placement, so the seed error is drawn from what P0 states
                std::normal_distribution<float> n0(0.0f, params(k).prior_pos_std);
                b.emplace(CountableBeliefState{truth.c.x() + n0(rng), truth.c.y() + n0(rng), k.pH, k.pw, k.ph, 0.0f}, params(k));
            }
            continue;
        }
        if (o.trunc > 0.10f or (e == Engine::OLD and old_gated(o, route[i]))) { b->predict(kDt); continue; }
        const auto f = make_frame(o, route[i], e);
        const auto t0 = std::chrono::steady_clock::now();
        b->update(f);
        r.upd_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        ++r.updates;
    }
    if (not b) return r;
    // errors, the box relabelled to the truth's quarter (w ↔ h with yaw + π/2 is the same box)
    auto s = b->state();
    auto P = b->covariance();
    double ey = std::remainder(double(s.yaw) - double(truth.yaw), M_PI);
    if (std::abs(ey) > M_PI / 4)
    {
        std::swap(s.w, s.h); std::swap(P(3, 3), P(4, 4));
        ey = std::remainder(ey - M_PI / 2, M_PI);
    }
    const std::array<double, 6> err{s.cx - truth.c.x(), s.cy - truth.c.y(), s.H - truth.H, s.w - truth.w, s.h - truth.h, ey};
    for (int d = 0; d < 6; ++d) r.nees[d] = err[d] * err[d] / std::max(1e-12, double(P(d, d)));
    return r;
}

std::pair<double, double> chi2_mean_interval(int N, double z)
{
    const double a = 2.0 / (9.0 * N);
    return {std::pow(1.0 - a - z * std::sqrt(a), 3), std::pow(1.0 - a + z * std::sqrt(a), 3)};
}
constexpr double kZ99 = 2.5758;

Box draw_box(const Cls& k, std::mt19937_64& rng, const Eigen::Vector2f& c0)
{
    std::normal_distribution<float> n(0.0f, 1.0f);
    return {c0 + 0.2f * Eigen::Vector2f(n(rng), n(rng)), 3.0f * float(M_PI) / 180.0f * n(rng), k.w, k.h, k.H};
}

struct Agg { int born = 0, n = 0, upd = 0, frames = 0; std::array<double, 6> nees{}; double us = 0; int born_first = 0; };
}   // namespace

int main(int argc, char** argv)
{
    const bool quick = argc > 1 and std::strcmp(argv[1], "--quick") == 0;
    if (argc > 1 and std::strcmp(argv[1], "--trace") == 0)
    {   // one seed of route A (bed), τ = 0.025: what each frame looked like, its NEW weight, and the OLD gate's verdict
        g_trace = true;
        std::mt19937_64 wr(1000);
        const Box truth = draw_box(kBed, wr, Eigen::Vector2f(0.0f, 0.0f));
        const auto r = run(kBed, truth, route_drive_turn(truth), 0.025f, Engine::NEW, 77, true);
        std::printf("born=%d at frame %d, %d updates\n", int(r.born), r.birth_frame, r.updates);
        return 0;
    }
    const int N = quick ? 20 : 100;
    const auto [lo, hi] = chi2_mean_interval(N, kZ99);
    std::printf("N=%d seeds; 99%% band of the mean of N chi2_1: [%.3f, %.3f]\n", N, lo, hi);
    const char* dof[6] = {"cx", "cy", "H", "w", "h", "yaw"};
    std::array<Agg, 3> keep{};   // route A bed τ=0.025, per engine (acceptance 1, 2)
    for (const float tau : {0.0f, 0.025f, 0.10f})
        for (const int route : {0, 1})
            for (const Cls* k : {&kBed, &kChair})
            {
                std::array<Agg, 3> agg{};
                for (int s = 0; s < N; ++s)
                {
                    std::mt19937_64 wr(1000 + s);
                    Box truth = draw_box(*k, wr, Eigen::Vector2f(0.0f, 0.0f));
                    std::uniform_real_distribution<float> ph(-float(M_PI), float(M_PI));
                    std::vector<Pose> rt;
                    if (route == 0)
                    {
                        if (k == &kBed) rt = route_drive_turn(truth);
                        else
                        {   // the chair 1 m beside the bed's route: the same route, a chair placed 1 m off its first leg
                            Box bed = draw_box(kBed, wr, Eigen::Vector2f(0.0f, 0.0f));
                            rt = route_drive_turn(bed);
                            const Eigen::Vector2f fw(std::cos(rt[0].th), std::sin(rt[0].th)), lf(-fw.y(), fw.x());
                            const Eigen::Vector2f c = Eigen::Vector2f(rt[0].x, rt[0].y) + 1.6f * fw + 1.0f * lf;
                            truth = Box{c, truth.yaw, k->w, k->h, k->H};
                        }
                    }
                    else rt = route_spin(truth, k == &kBed ? 3.0f : 1.6f, ph(wr));
                    for (const Engine e : {Engine::NEW, Engine::OLD, Engine::NOMOT})
                    {
                        // birth on route A only; route B grades the update (the object is seeded on its first view)
                        const auto r = run(*k, truth, rt, tau, e, 77 + s, route == 0);
                        auto& a = agg[int(e)];
                        ++a.n; a.frames += r.frames;
                        if (not r.born) continue;
                        ++a.born; a.upd += r.updates; a.us += r.upd_us;
                        for (int d = 0; d < 6; ++d) a.nees[d] += r.nees[d];
                    }
                }
                std::printf("\n== route %s  %-5s  tau=%.3f s\n", route == 0 ? "A drive+turn" : "B fast spin ", k->tag, tau);
                for (const Engine e : {Engine::NEW, Engine::OLD, Engine::NOMOT})
                {
                    const auto& a = agg[int(e)];
                    std::printf("  %-5s born %3d/%d  updates/run %.1f (of %.1f detected frames)  update %.0f us",
                                name(e), a.born, a.n, a.born ? double(a.upd) / a.born : 0.0, double(a.frames) / a.n,
                                a.upd ? a.us / a.upd : 0.0);
                    std::printf("  NEES/DOF:");
                    for (int d = 0; d < 6; ++d) std::printf(" %s %.2f", dof[d], a.born ? a.nees[d] / a.born : 0.0);
                    std::printf("\n");
                }
                const auto& nw = agg[int(Engine::NEW)];
                if (tau == 0.025f)
                {
                    if (route == 0 and k == &kBed) { CHECK(nw.born >= (95 * N) / 100); keep = agg; }
                    for (const int d : {0, 1, 5})
                        if (nw.born > 0) CHECK(nw.nees[d] / nw.born <= hi);
                }
            }
    std::printf("\ncost (route A bed, tau 0.025): camera updates/run NEW %.1f vs OLD %.1f\n",
                keep[0].born ? double(keep[0].upd) / keep[0].born : 0.0, keep[1].born ? double(keep[1].upd) / keep[1].born : 0.0);
    std::printf(bad ? "FAILED (%d)\n" : "ALL PASS\n", bad);
    return bad ? 1 : 0;
}
