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
//  - per RUN, shared: the camera boundary error, a shift N(0, b²) per axis, b = kZedYoloBoundaryStdM, and a turn N(0, 0.03²) about
//    the object — the static sig2_cam the model stages, PERSISTENT (ρ_cam = 1 staged; one draw per run). BB2 round 1: this was a
//    fresh draw per frame with ρ_cam = 0 staged, and the engine is over-confident on that combination with NO motion at all
//    (parked, --static 2.5: NEES cx 1.39 cy 1.84 bed, 1.53 / 1.33 chair, band [0.67, 1.40]; persistent + ρ = 1: 0.98 / 0.96 and
//    1.12 / 1.03) — a ρ_cam = 0 finding about the latent, outside the motion model, reported in task-BB2-report.md. In Webots a
//    still camera renders the same image and YOLO the same mask (camera_timing.py: 80 % of still triples identical), so a
//    persistent boundary error is also the physical case. These static terms are drawn from what the model stages: they are not
//    under test;
//  - per frame, ego-motion: the image was exposed at t + δ but registered with the pose at t. Round 2 (review N3): the truth's
//    timing is NOT the engine's — each run takes one of the four MEASURED runs (its mean lag and its jitter, paired as measured,
//    camera_timing.py) and each frame draws δ = lag_run + Laplace(sd τ_run) (heavier-tailed than the model's Gaussian; see
//    THE TRUTH'S TIMING below). The whole cloud is moved RIGIDLY by the exact C(t)·Δ(δ)⁻¹·C(t)⁻¹, Δ the camera's own motion over
//    δ (v·δ forward, ω·δ turn) — the engine's model is its first-order form. The engine is told the pooled δ̄ = 7.5 ms and
//    τ_eff = (τ² + var(δ̄_run))^½ = 6.9 ms, graded at that, and printed with τ_eff misspecified × ½ and × 2.
//
// THE ROUTES (bedpilot2 P01/P02 gt_error.csv, the bedroom windows, read in task-BB2-report.md):
//  (A) DRIVE-AND-TURN, from P01's room latch (BB1 §3.3: 1.14 m short of the foot face, 0.43 m off the bed's axis — the first frame
//      that may give birth evidence): driving at the logged 0.55 m/s, decelerating as logged (0.55, 0.55, 0.50, 0.30, 0.11, 0.05 m/s
//      at 0.27 s steps), then turning away at the logged rates (−0.08 … −0.90 rad/s) — the door-close turn that starved P01/P02.
//      The chair stands 1.6 m ahead and 1 m to the side of the route (route A seeds no birth for it without moving frames either).
//  (A45) the same drive laid out about the bed turned 45° (round 2, review N2): the robot moves at 45° to the room axes, the
//      object stays room-aligned — where the round-1 per-axis birth weight read differently.
//  (B) FAST SPIN: parked (bed 3.0 m, chair 1.6 m from the object), a full turn at the logged peak 0.94 rad/s, so the object crosses
//      the image edge to edge, centre included. Route B grades the update only: the belief is seeded on the first view.
//  (B0) route B with the image edge removed (--unbounded-fov on the SAME frames: detection, truncation and gating decided on the
//      bounded image): the matched ablation of review N1.
// Seeds: the harness does not model the engine's birth-seed placement, so the belief is seeded at the truth plus a draw from the
// model's own position prior (prior_pos_std), the class prior sizes and the room axis — the seed error is what P0 states.
//
// THE ENGINES compared on the same draws:
//  NEW   (BB2) birth weight = motion_weight_reference.h (the fitter's frame_weight is checked against it in fitter_self_test).
//                 Its UPDATE path, per round 4: by DEFAULT (the shipped split, Model.BB2ContinuousUpdate = false) exactly OLD's —
//                 the old gate, the old tuned MotionCm common-mode, no lag compensation — so NEW and OLD differ ONLY in when the
//                 belief is born. With --continuous (the flag on): every untruncated frame updates; the points are
//                 lag-compensated (δ̄) and fresh_cam = the timing common-mode (countable_motion.h at the engine's τ_eff: the
//                 rank-one 2×2 block in cx, cy and τ²ω² on yaw) plus the run share on b_cam.
//                 ⚠ The harness has no LiDAR: on a frame the gate refuses it only predicts, whereas the agents run a LiDAR-only
//                 update there (with BASE's fresh_L = the MotionCm variances on the default path). That update is not graded here.
//  OLD   (BASE)   moving (v > 0.05 or ω > 0.10 or dotd > 0.05) and radius > 0.35 ⇒ predict-only and birth evidence 0; the frames
//                 it admits carry the old tuned MotionCm common-mode, written out below; no lag compensation.
//  NOMOT (control) every untruncated frame updates, no lag compensation, fresh_cam = 0 — what the timing model protects against.
// Birth: rc::InstanceTracker (BirthFrames 8, the bed's gates), evidence per look = rc::birth::evidence(conf 0.8, Z, weight); the
// residual-grid fusion, the plausibility and the look ACF are off (each only multiplies; a stricter birth than live).
//
// ACCEPTANCE (N = 100 seeds; round 2):
//  (1) routes A and A45: NEW births the bed and the chair in ≥ 95 of 100 seeds each, from moving frames only.
//  (2) routes A and A45, bed and chair: NEW's per-DOF NEES (cx, cy, yaw) inside the TWO-SIDED 99 % band of the mean of N χ²₁
//      (Wilson–Hilferty); (2') size (w, h): not above the band (over-confidence fails; the size posterior stays near the class
//      prior on these short routes and reads far BELOW the band — under-confidence, reported, not a motion-model property).
//  (3) the test bites: OLD fails (1) (CHECKed). NOMOT leaving the band of (2) is printed only (round 4, m-3: the bite is not
//      established — extent runaways, task-BB2-report.md R3.6).
//  (4) the birth weight is unchanged when the room is turned about z (30°, 45°, 60°) on every frame of route A, and the round-1
//      per-axis form is not (the bite).
//  --quick: the same at the measured τ_eff only (the everyday ctest). The full run adds τ_eff × ½ and × 2, printed, not graded.
//  --spin (routes B, B0) and --rho0 (ρ_cam = 0 staged, the static error fresh per frame) run the same CHECKs as the slow
//  KNOWN-FAILING ctests (task-BB2-report.md Round 2). Diagnostics: --static S, --trace, --trace-b [seed], --no-clipped,
//  --unbounded-fov, --no-top, --depth-unobs X, --no-cam-latent, --no-size-latent.
// Cost printed: camera updates per run (NEW vs OLD) and the mean update time.
// Run: ./motion_weight_test   (--quick: k = 1 only)
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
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
#include "motion_weight_reference.h"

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

bool g_print_wild = false;       // --print-wild (REPORT ONLY): one line per wild run
bool g_run_fresh = false;        // --run-fresh (DIAGNOSTIC): round 2's staging of the lag's run share (fresh)
bool g_continuous = false;       // --continuous: NEW's update path is the continuous one (Model.BB2ContinuousUpdate = true);
                                 // default = the SHIPPED split (BB2 round 3): NEW birth weight, the OLD gate on moving frames' updates
bool g_unbounded_fov = false;   // --unbounded-fov (DIAGNOSTIC): see observe()
// The footprint's one-face precision boost. 0 as in round 1 (graded basis). ⚠ The bed and chair agents run 20000
// (AI2DepthUnobsPrecision, bed_concept/etc/config.toml, chair_concept/etc/countable.toml): --depth-unobs 20000 reproduces it, and
// there the chair's w is over-confident on route A (a class-mean pull counted per frame) — ledgered in task-BB2-report.md Round 2.
float g_depth_unobs = 0.0f;
bool g_no_top = false;          // --no-top (DIAGNOSTIC): z_top_obs off
bool g_no_cross = false;        // --no-cross (DIAGNOSTIC): the fresh block's (cx, cy) cross term off
bool g_spin = false;            // --spin: route B only (the KNOWN-FAILING ctest; see ACCEPTANCE)
bool g_rho0 = false;            // --rho0: fresh static error per frame, ρ_cam = 0 staged (review N3; graded, see main)
int g_diag_latent = 0;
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

// The camera's static shared error of this run: a boundary shift and a turn about the object (one draw per run, see THE ERRORS).
struct StaticErr { Eigen::Vector2f shift; float turn; };

// THE TRUTH'S TIMING (BB2 round 2, review N3: not the engine's numbers, not its Gaussian). Each run draws ONE of the four measured
// runs (camera_timing.py --pose est on bedpilot3 P01–P04, round 2: the mount behind the centre) — its own mean lag and its own
// jitter, paired as measured — and each frame draws δ = lag_run + a LAPLACE jitter of sd τ_run (heavier-tailed than the model's
// Gaussian). The engine is told δ̄ = the pooled 7.5 ms and τ_eff = (τ² + var(δ̄_run))^½; the truth never is.
struct RunTiming { float lag, tau; };
constexpr std::array<RunTiming, 4> kMeasuredRuns{{{0.0079f, 0.0019f}, {0.0017f, 0.0073f}, {0.0093f, 0.0052f}, {0.0120f, 0.0058f}}};
Obs observe(const Box& b, const std::vector<Sample>& surf, const Pose& c, float lag, float tau, const StaticErr& se,
            std::mt19937_64& rng)
{
    Obs o;
    const Eigen::Vector3f cam(c.x, c.y, kCamZ);
    const Eigen::Vector2f fw(std::cos(c.th), std::sin(c.th)), rt(std::sin(c.th), -std::cos(c.th));
    const float bx = 2.0f * kTanX / 1280.0f, by = 2.0f * kTanY / 720.0f;   // one pixel, normalised
    double wsum = 0, wb = 0, sx = 0, sy = 0, sz = 0, wclip = 0;
    std::vector<Eigen::Vector3f> in, beyond;
    for (const auto& sm : surf)
    {
        if (sm.n.dot(cam - sm.p) <= 0.0f) continue;              // back-facing (a box is convex: no other self-occlusion)
        const Eigen::Vector3f d = sm.p - cam;
        const float Z = d.head<2>().dot(fw);
        if (Z < 0.2f) continue;
        const float xn = d.head<2>().dot(rt) / Z, yn = -d.z() / Z;
        if (std::abs(xn) > kTanX or std::abs(yn) > kTanY) { wclip += 1.0 / (double(Z) * Z); beyond.push_back(sm.p); continue; }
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
    // --unbounded-fov (DIAGNOSTIC, the matched ablation of review N1): the SAME frames (detection, truncation and gating decided on
    // the bounded image above) but the cloud also carries the camera-facing surface beyond the image edge — clipping removed with
    // the update count held.
    if (g_unbounded_fov) in.insert(in.end(), beyond.begin(), beyond.end());
    // errors: per point, the static boundary error (shift + turn about the TRUE centre), the pose-timing error (rigid)
    std::normal_distribution<float> N01(0.0f, 1.0f);
    const Eigen::Vector2f shift = se.shift;
    std::exponential_distribution<float> E1(1.0f);
    const float turn = se.turn, delta = lag + tau * std::sqrt(0.5f) * (E1(rng) - E1(rng));   // Laplace, sd τ (see THE TRUTH'S TIMING)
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
rc::motion_cm::Twist twist(const Pose& c) { return {Eigen::Vector3f(c.v * std::cos(c.th), c.v * std::sin(c.th), 0.0f), c.om}; }
Eigen::Vector3f cam_pos(const Pose& c) { return {c.x, c.y, kCamZ}; }
Eigen::Vector3f centre3(const Obs& o) { return {o.centroid.x(), o.centroid.y(), 0.0f}; }
// NEW: the engine's measured timing model (countable_motion.h) at the timing the engine is told: g_tau_model = k·τ_eff (the birth
// weight's per-frame marginal); the update splits it as the fitter does (round 3, I-C) — fresh k·τ (jitter), run share k·σ_run.
float g_tau_model = rc::motion_cm::kZedMaskTimingStdS;
float tau_scale() { return g_tau_model / rc::motion_cm::kZedMaskTimingStdS; }
rc::motion_cm::Vars new_vars(const Obs& o, const Pose& c)
{
    Eigen::Vector3f lever = centre3(o) - cam_pos(c); lever.z() = 0.0f;
    return rc::motion_cm::common_mode_vars(twist(c), lever, tau_scale() * rc::motion_cm::kZedMaskJitterS, 0.0f);
}
rc::motion_cm::RunVars new_run(const Obs& o, const Pose& c)
{
    Eigen::Vector3f lever = centre3(o) - cam_pos(c); lever.z() = 0.0f;
    return rc::motion_cm::run_share_vars(twist(c), lever, tau_scale() * rc::motion_cm::kZedMaskLagRunStdS);
}
// OLD (BASE, 902a59a4): the tuned MotionCm form, written out here as the control it now is — gain · max(dotd, v + 2.0·ω) ·
// √min(1, (r/0.5)²) per channel, gains 0.10 / 0.20 / 0.12 — behind the binary gate, with no lag compensation.
struct OldVars { float pos, size, yaw; };
OldVars old_vars(const Obs& o, const Pose& c)
{
    const float mag = std::max(std::abs(o.dotd), std::abs(c.v) + 2.0f * std::abs(c.om));
    const float per = std::clamp((o.radius / 0.5f) * (o.radius / 0.5f), 0.0f, 1.0f);
    return {std::pow(0.10f * mag, 2.0f) * per, std::pow(0.20f * mag, 2.0f) * per, std::pow(0.12f * mag, 2.0f) * per};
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
    const Eigen::Vector2f v(c.v * std::cos(c.th), c.v * std::sin(c.th));
    return motion_weight_reference::weight(v, c.om, o.centroid - Eigen::Vector2f(c.x, c.y), g_tau_model,
                                           rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM, false);
}

CountableBeliefParams params(const Cls& k)
{
    CountableBeliefParams p;
    p.sigma_base_m = kSigmaN; p.model_sigma_m = 0.0f;
    p.prior_footprint_m = k.pw; p.prior_footprint_std = k.pw_std; p.prior_depth_m = k.ph; p.prior_depth_std = k.ph_std;
    p.prior_height_m = k.pH; p.prior_height_std = k.pH_std;
    p.plaus_height_min = 0.3f; p.plaus_height_soft = 0.08f;
    p.depth_unobs_precision = g_depth_unobs;   // the agent's footprint share (bed/chair configs: 20000); --depth-unobs X overrides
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
    if (g_no_top) f.z_top_obs = -1.0f;   // DIAGNOSTIC --no-top: the observed-top anchor off
    f.wall.ok = false;
    f.sigma_pose = Eigen::Vector3d(1e-10, 1e-10, 0.0).asDiagonal();
    f.robot_xy = Eigen::Vector2f(c.x, c.y); f.camera_xy = f.robot_xy;
    f.dt_s = kDt;
    rc::LatentView v;
    v.range_m = o.Z;
    if (e == Engine::NEW and g_continuous)
    {
        // the mean lag compensated on the points (the fitter does it at ingest), the jitter as the fresh common-mode
        for (auto& p : f.points) p += rc::motion_cm::lag_shift(twist(c), p - cam_pos(c), rc::motion_cm::kZedMaskLagS);
        const auto m = new_vars(o, c);
        v.mot_pos_var_xx = m.pos_x; v.mot_pos_var_yy = m.pos_y; v.mot_pos_cov_xy = m.pos_xy; v.mot_size_var = m.size; v.mot_yaw_var = m.yaw;
        const auto rs = new_run(o, c);
        if (not g_run_fresh) { v.run_pos_var = rs.pos; v.run_yaw_var = rs.yaw; }
        else
        {   // --run-fresh (DIAGNOSTIC, round 2's staging): the run share re-drawn every frame, folded into the fresh block
            const float k2 = (rc::motion_cm::kZedMaskLagRunStdS * rc::motion_cm::kZedMaskLagRunStdS)
                           / (rc::motion_cm::kZedMaskJitterS * rc::motion_cm::kZedMaskJitterS);
            v.mot_pos_var_xx *= 1.0f + k2; v.mot_pos_var_yy *= 1.0f + k2; v.mot_pos_cov_xy *= 1.0f + k2; v.mot_yaw_var *= 1.0f + k2;
        }
    }
    else if (e == Engine::OLD or e == Engine::NEW)   // the frames the gate admits carry the old MotionCm common-mode (BASE's
    {                                                // update path; NEW's too by default — round 4: the split is BASE + birth)
        const auto m = old_vars(o, c);
        v.mot_pos_var_xx = m.pos; v.mot_pos_var_yy = m.pos; v.mot_size_var = m.size; v.mot_yaw_var = m.yaw;
    }
    const auto li = rc::persistent_latent_inputs({0.03f, 0.02f, kYawCm}, v);
    f.sig2_cam = li.sig2_cam; f.sig2_L = li.sig2_L; f.fresh_cam = li.fresh;
    f.fresh_L = (e == Engine::NEW and g_continuous) ? li.fresh_L : li.fresh;   // as the fitter stages it (no rays here: inert)
    f.run_cam = li.run_cam;
    f.rho_cam.fill(g_rho0 ? 0.0f : 1.0f);   // persistent b_cam, as drawn (THE ERRORS); --rho0: fresh, as drawn
    f.fresh_cam_xy = g_no_cross ? 0.0f : li.fresh_xy;   // the timing block is rank one in (cx, cy) (review N2); --no-cross: diag
    if (g_diag_latent == 1) { f.sig2_cam.fill(0.0f); }                         // DIAGNOSTIC --no-cam-latent
    if (g_diag_latent == 2) { f.sig2_cam[2] = f.sig2_cam[3] = f.sig2_cam[4] = 0.0f; }   // DIAGNOSTIC --no-size-latent
    return f;
}

struct RunOut
{
    bool born = false; int birth_frame = -1, updates = 0, frames = 0;
    std::array<double, 6> nees{};   // cx, cy, H, w, h, yaw (relabelled to the truth's quarter)
    double upd_us = 0.0;
    double max_step = 0.0; int max_step_k = -1, max_gn = 0; bool j_negative = false;   // REPORT ONLY (I-B)
};

// Route → birth (tracker) → updates. The belief is seeded at the birth frame's cloud centroid with the class prior sizes and the
// room axis (yaw 0); the truth's yaw is ~N(0, 3°) about the room axis.
bool g_trace = false;
bool g_no_clipped = false;
// --no-clipped (DIAGNOSTIC, never graded as acceptance): frames whose object is cut by the image edge predict only
bool g_trace_b = false;   // --trace-b (DIAGNOSTIC): per-update trace of route B
RunOut run(const Cls& k, const Box& truth, const std::vector<Pose>& route, bool timing, Engine e, std::uint64_t seed,
           bool birth_needed)
{
    std::mt19937_64 rng(seed);
    float lag = 0.0f, tau = 0.0f;   // timing = false: no timing error at all (the --static diagnostic)
    if (timing)
    {
        const auto& m = kMeasuredRuns[std::uniform_int_distribution<int>(0, int(kMeasuredRuns.size()) - 1)(rng)];
        lag = m.lag; tau = m.tau;
    }
    const auto surf = surface(truth);
    RunOut r;
    rc::TrackerParams tp; tp.gate_fallback_m = 1.0f; tp.detection_noise_m = 0.6f; tp.birth_frames = 8.0f;
    tp.birth_min_sep_m = 1.2f; tp.birth_match_m = 0.6f;
    rc::InstanceTracker tracker; tracker.set_params(tp);
    const rc::birth::Detectability det{0.50f, 2.5f, 2.0f};
    std::optional<CountableBelief> b;
    std::normal_distribution<float> N01(0.0f, 1.0f);
    const float bs = rc::kZedYoloBoundaryStdM;
    StaticErr se;
    se.shift = Eigen::Vector2f(bs * N01(rng), bs * N01(rng));
    se.turn = kYawCm * N01(rng);
    for (std::size_t i = 0; i < route.size(); ++i)
    {
        if (g_rho0)
        {   // --rho0: the static shared error re-drawn EVERY frame, and ρ_cam = 0 staged — the matched fresh case (review N3)
            se.shift = Eigen::Vector2f(bs * N01(rng), bs * N01(rng));
            se.turn = kYawCm * N01(rng);
        }
        const auto o = observe(truth, surf, route[i], lag, tau, se, rng);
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
        if (o.trunc > 0.10f or (e == Engine::OLD and old_gated(o, route[i])) or (g_no_clipped and o.clipped > 0.0f)
            or (e == Engine::NEW and not g_continuous and old_gated(o, route[i])))   // the split: the old update gate (round 3)
        { b->predict(kDt); continue; }
        const auto f = make_frame(o, route[i], e);
        const auto t0 = std::chrono::steady_clock::now();
        const auto s_before = b->state();
        if (g_trace_b)
        {   // DIAGNOSTIC: which points pull w, at the state before the update — the per-point term's GN pull −Σ J d / R, split by
            // where the point sits in the box's local frame (|lx| / (w/2) > |ly| / (h/2) and not on top ⇒ an END face, ...)
            double pull_w[4] = {0, 0, 0, 0}, pull_cx[4] = {0, 0, 0, 0}; int n[4] = {0, 0, 0, 0};
            const float cy_ = std::cos(s_before.yaw), sy_ = std::sin(s_before.yaw);
            for (std::size_t q = 0; q < f.points.size(); ++q)
            {
                const auto& pt = f.points[q];
                const float lx = cy_ * (pt.x() - s_before.cx) + sy_ * (pt.y() - s_before.cy);
                const float ly = -sy_ * (pt.x() - s_before.cx) + cy_ * (pt.y() - s_before.cy);
                const float d = b->sdf_prim(pt, s_before, 0);
                const auto J = b->sdf_jacobian(pt, s_before, 0);
                const int g = pt.z() > s_before.H - 0.05f ? 0 : (std::abs(lx) / (0.5f * s_before.w) > std::abs(ly) / (0.5f * s_before.h) ? 1 : 2);
                const int gi = (g == 1 and d < 0.0f) ? 3 : g;   // 3 = an END-face point INSIDE the box
                pull_w[gi] += -J(3) * d / f.R[q]; pull_cx[gi] += -J(0) * d / f.R[q]; ++n[gi];
            }
            std::printf("    pull on w  [top %d: %+.0f] [end-out %d: %+.0f] [long-face %d: %+.0f] [end-inside %d: %+.0f]   on cx: %+.0f %+.0f %+.0f %+.0f\n",
                        n[0], pull_w[0], n[1], pull_w[1], n[2], pull_w[2], n[3], pull_w[3], pull_cx[0], pull_cx[1], pull_cx[2], pull_cx[3]);
        }
        b->update(f);
        if (g_trace_b)
        {   // DIAGNOSTIC (--trace-b): per update, the frame's clipping and what it did to cx and w, against the truth
            const auto sa = b->state();
            const auto P = b->covariance();
            std::printf("  upd k=%zu clipped=%.2f trunc=%.3f npts=%zu xn=%.2f  cx %.3f->%.3f (truth %.3f, sd %.3f)  w %.3f->%.3f (truth %.3f, sd %.3f)"
                        "  h %.3f yaw %.3f\n", i, o.clipped, o.trunc, o.pts.size(), o.xn, s_before.cx, sa.cx, truth.c.x(),
                        std::sqrt(P(0, 0)), s_before.w, sa.w, truth.w, std::sqrt(P(3, 3)), sa.h, sa.yaw);
            std::printf("    before H %.3f w %.3f h %.3f | after H %.3f w %.3f h %.3f | gn %d\n", s_before.H, s_before.w, s_before.h, sa.H, sa.w, sa.h, b->last_gn_iters());
            const auto& J = b->dbg_gn_energy();
            if (not J.empty()) std::printf("    J: first %.6g  last %.6g  (%zu accepted values)\n", J.front(), J.back(), J.size());
        }
        r.upd_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        ++r.updates;
        {   // REPORT ONLY (re-review 2, I-B): the largest single-update move and GN iteration count of the run
            const auto sa = b->state();
            const double mv = std::max({std::abs(double(sa.cx - s_before.cx)), std::abs(double(sa.cy - s_before.cy)),
                                        std::abs(double(sa.w - s_before.w)), std::abs(double(sa.h - s_before.h))});
            if (mv > r.max_step) { r.max_step = mv; r.max_step_k = int(i); }
            r.max_gn = std::max(r.max_gn, b->last_gn_iters());
            const auto& J = b->dbg_gn_energy();
            if (not J.empty() and J.back() < 0.0) r.j_negative = true;
        }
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

struct Agg
{
    int born = 0, n = 0, upd = 0, frames = 0; std::array<double, 6> nees{}; double us = 0; int born_first = 0;
    int wild = 0;   // REPORT ONLY: runs with a DOF's NEES above χ²₁'s 0.999 quantile (10.83) — tells rare runaways from a bias
    std::array<double, 6> nees_med{};
    std::array<std::vector<double>, 6> all{};
};
}   // namespace

int main(int argc, char** argv)
{
    const bool quick = argc > 1 and std::strcmp(argv[1], "--quick") == 0;
    for (int a = 1; a < argc; ++a)
    {
        if (std::strcmp(argv[a], "--no-clipped") == 0) g_no_clipped = true;
        if (std::strcmp(argv[a], "--unbounded-fov") == 0) g_unbounded_fov = true;
        if (std::strcmp(argv[a], "--continuous") == 0) g_continuous = true;
        if (std::strcmp(argv[a], "--run-fresh") == 0) g_run_fresh = true;
        if (std::strcmp(argv[a], "--print-wild") == 0) g_print_wild = true;
        if (std::strcmp(argv[a], "--no-top") == 0) g_no_top = true;
        if (std::strcmp(argv[a], "--rho0") == 0) g_rho0 = true;
        if (std::strcmp(argv[a], "--no-cross") == 0) g_no_cross = true;
        if (std::strcmp(argv[a], "--spin") == 0) g_spin = true;
        if (std::strcmp(argv[a], "--depth-unobs") == 0 and a + 1 < argc) std::from_chars(argv[a + 1], argv[a + 1] + std::strlen(argv[a + 1]), g_depth_unobs);
    }
    if (argc > 1 and std::strcmp(argv[1], "--trace") == 0)
    {   // one seed of route A (bed): what each frame looked like, its NEW weight, and the OLD gate's verdict
        g_trace = true;
        std::mt19937_64 wr(1000);
        const Box truth = draw_box(kBed, wr, Eigen::Vector2f(0.0f, 0.0f));
        const auto r = run(kBed, truth, route_drive_turn(truth), true, Engine::NEW, 77, true);
        std::printf("born=%d at frame %d, %d updates\n", int(r.born), r.birth_frame, r.updates);
        return 0;
    }
    if (argc > 1 and std::strcmp(argv[1], "--trace-b") == 0)
    {   // DIAGNOSTIC: route B (fast spin) of the bed for the seeds given (default 0..9), per update
        g_trace_b = true;
        for (int a = 1; a < argc; ++a)
        {
            if (std::strcmp(argv[a], "--no-top") == 0) g_no_top = true;
            if (std::strcmp(argv[a], "--depth-unobs") == 0 and a + 1 < argc) std::from_chars(argv[a + 1], argv[a + 1] + std::strlen(argv[a + 1]), g_depth_unobs);
            if (std::strcmp(argv[a], "--no-cam-latent") == 0) g_diag_latent = 1;
            if (std::strcmp(argv[a], "--no-size-latent") == 0) g_diag_latent = 2;
        }
        bool chair = false;
        for (int a = 1; a < argc; ++a) if (std::strcmp(argv[a], "--chair") == 0) chair = true;
        const Cls& K = chair ? kChair : kBed;
        int s0 = 0, s1 = 10;
        if (argc > 2) std::from_chars(argv[2], argv[2] + std::strlen(argv[2]), s0), s1 = s0 + 1;
        for (int s = s0; s < s1; ++s)
        {
            std::mt19937_64 wr(1000 + s);
            Box truth = draw_box(K, wr, Eigen::Vector2f(0.0f, 0.0f));
            std::uniform_real_distribution<float> ph(-float(M_PI), float(M_PI));
            const auto rt = route_spin(truth, chair ? 1.6f : 3.0f, ph(wr));
            const auto r = run(K, truth, rt, true, Engine::NEW, 77 + s, false);
            std::printf("seed %d: NEES cx %.2f cy %.2f w %.2f h %.2f yaw %.2f\n", s, r.nees[0], r.nees[1], r.nees[3], r.nees[4], r.nees[5]);
        }
        return 0;
    }
    if (argc > 1 and std::strcmp(argv[1], "--static") == 0)
    {   // DIAGNOSTIC: parked, looking at the object from `standoff`, no motion at all (the timing model is exactly inert)
        float standoff = 2.5f;
        if (argc > 2) std::from_chars(argv[2], argv[2] + std::strlen(argv[2]), standoff);
        const int Nd = 100;
        for (const Cls* k : {&kBed, &kChair})
        {
            Agg a{};
            for (int s = 0; s < Nd; ++s)
            {
                std::mt19937_64 wr(1000 + s);
                const Box truth = draw_box(*k, wr, Eigen::Vector2f(0.0f, 0.0f));
                std::uniform_real_distribution<float> ph(-float(M_PI), float(M_PI));
                const float phase = ph(wr);
                const Eigen::Vector2f at = truth.c + standoff * Eigen::Vector2f(std::cos(phase), std::sin(phase));
                std::vector<Pose> rt(30, Pose{at.x(), at.y(), phase + float(M_PI), 0.0f, 0.0f});
                const auto r = run(*k, truth, rt, false, Engine::NEW, 77 + s, false);
                if (not r.born) continue;
                ++a.born; for (int d = 0; d < 6; ++d) a.nees[d] += r.nees[d];
            }
            std::printf("static %s standoff %.1f: n %d  NEES cx %.2f cy %.2f H %.2f w %.2f h %.2f yaw %.2f\n", k->tag, standoff, a.born,
                        a.nees[0] / a.born, a.nees[1] / a.born, a.nees[2] / a.born, a.nees[3] / a.born, a.nees[4] / a.born,
                        a.nees[5] / a.born);
        }
        return 0;
    }
    const int N = 100;   // --quick keeps the 100 seeds (the NOMOT bite needs the narrow band) and drops the τ × ½, × 2 passes
    const auto [lo, hi] = chi2_mean_interval(N, kZ99);
    std::printf("N=%d seeds; truth timing: per run one of the 4 measured runs (lag, tau), Laplace jitter; engine: lag %.1f ms, "
                "tau_eff %.1f ms; rho_cam %s; 99%% band of the mean of N chi2_1: [%.3f, %.3f]\n", N, 1e3 * rc::motion_cm::kZedMaskLagS,
                1e3 * rc::motion_cm::kZedMaskTimingStdS, g_rho0 ? "0 (fresh static error)" : "1 (persistent static error)", lo, hi);
    const char* dof[6] = {"cx", "cy", "H", "w", "h", "yaw"};
    const auto in_band = [&](const Agg& a, int d) { const double m = a.nees[d] / a.born; return m >= lo and m <= hi; };
    const auto not_over = [&](const Agg& a, int d) { return a.nees[d] / a.born <= hi; };

    // (4) ROOM-ORIENTATION INVARIANCE of the birth weight (review N2), on every frame of route A of every seed: the same scene turned
    //     about z by 45° (and by 30°, 60°) gives the same weight. The round-1 per-axis form is printed beside it (the bite).
    if (not g_spin)
    {
        double max_new = 0.0, max_r1 = 0.0;
        const float s2 = rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM, t2 = g_tau_model * g_tau_model;
        const auto per_axis_r1 = [&](const Eigen::Vector2f& v, float wz, const Eigen::Vector2f& c)
        {
            const float ux = v.x() - wz * c.y(), uy = v.y() + wz * c.x();
            const float mx = t2 * ux * ux, my = t2 * uy * uy;
            return (mx == 0.0f and my == 0.0f) ? 1.0f : 0.5f * (s2 / (s2 + mx) + s2 / (s2 + my));
        };
        for (int sd = 0; sd < N; ++sd)
        {
            std::mt19937_64 wr(1000 + sd);
            const Box truth = draw_box(kBed, wr, Eigen::Vector2f(0.0f, 0.0f));
            for (const auto& c : route_drive_turn(truth))
            {
                const Eigen::Vector2f v(c.v * std::cos(c.th), c.v * std::sin(c.th)), lev = truth.c - Eigen::Vector2f(c.x, c.y);
                const float w0 = motion_weight_reference::weight(v, c.om, lev, g_tau_model, s2, false), r0 = per_axis_r1(v, c.om, lev);
                for (const float ang : {float(M_PI) / 4.0f, float(M_PI) / 6.0f, float(M_PI) / 3.0f})
                {
                    const Eigen::Rotation2Df R(ang);
                    const float w1 = motion_weight_reference::weight(R * v, c.om, R * lev, g_tau_model, s2, false);
                    max_new = std::max(max_new, double(std::abs(w1 - w0)));
                    max_r1 = std::max(max_r1, double(std::abs(per_axis_r1(R * v, c.om, R * lev) - r0)));
                }
            }
        }
        std::printf("(4) birth weight under a turn of the room: max |dw| %.2e (round-1 per-axis form: %.2e)\n", max_new, max_r1);
        CHECK(max_new <= 16.0 * double(std::numeric_limits<float>::epsilon()));
        CHECK(max_r1 > 16.0 * double(std::numeric_limits<float>::epsilon()));   // the bite: the round-1 form fails the same check

        // (5) LEDGER 3 REGRESSION (round 3): route B0 bed, seed 51, the continuous update path. With the rank-one timing block
        //     staged as a dense (singular) 2×2 the joint energy was unbounded below (J 254 → −6.6e53 in one accepted update) and the
        //     box was sent 8.7 m away (NEES cx 1e4); staged in its eigenbasis it stays a well-posed update.
        const bool c_was = g_continuous, f_was = g_unbounded_fov;
        g_continuous = true; g_unbounded_fov = true;
        std::mt19937_64 wr(1000 + 51);
        const Box truth = draw_box(kBed, wr, Eigen::Vector2f(0.0f, 0.0f));
        std::uniform_real_distribution<float> ph(-float(M_PI), float(M_PI));
        const auto r51 = run(kBed, truth, route_spin(truth, 3.0f, ph(wr)), true, Engine::NEW, 77 + 51, false);
        g_continuous = c_was; g_unbounded_fov = f_was;
        const double worst = *std::ranges::max_element(r51.nees);
        std::printf("(5) ledger-3 regression (B0 bed seed 51, continuous): worst NEES %.2f\n", worst);
        CHECK(r51.born and worst < 10.83);
    }

    std::array<Agg, 3> keep{};          // route A bed at the measured τ, per engine (the cost line)
    bool old_fails_1 = false, nomot_fails = false;
    // routes: 0 = A (drive+turn, along the room axes), 2 = A45 (the same drive at 45° to the room axes, review N2), 1 = B (spin),
    // 3 = B0 (the same spin with the image edge removed, --unbounded-fov on the same frames: the timing model isolated from the
    // field-of-view failure N1 — the route where the timing term matters, so the NOMOT bite lives here; on A/A45 the timing
    // displacement, τ_eff·0.55 m/s ≈ 4 mm, is small beside the 2.9 cm boundary error and NOMOT is in the band too).
    // --spin runs the spins B and B0 (the slow KNOWN-FAILING ctest: rare GN runaways, task-BB2-report.md Round 2); otherwise A
    // and A45, graded.
    const std::vector<int> routes = g_spin ? std::vector<int>{1, 3} : std::vector<int>{0, 2};
    const char* rname[4] = {"A drive+turn   ", "B fast spin    ", "A45 drive@45deg", "B0 spin, no FOV"};
    for (const float k_tau : {1.0f, 0.5f, 2.0f})   // the engine's τ_eff = k × the measured (graded at k = 1; ½ and 2 printed)
    {
        if (quick and k_tau != 1.0f) continue;
        g_tau_model = k_tau * rc::motion_cm::kZedMaskTimingStdS;
        for (const int route : routes)
            for (const Cls* k : {&kBed, &kChair})
            {
                const bool fov_was = g_unbounded_fov;
                if (route == 3) g_unbounded_fov = true;
                std::array<Agg, 3> agg{};
                for (int s = 0; s < N; ++s)
                {
                    std::mt19937_64 wr(1000 + s);
                    Box truth = draw_box(*k, wr, Eigen::Vector2f(0.0f, 0.0f));
                    std::uniform_real_distribution<float> ph(-float(M_PI), float(M_PI));
                    std::vector<Pose> rt;
                    if (route == 0 or route == 2)
                    {
                        // A45: the route laid out about a bed turned 45° — the robot drives and turns at 45° to the room axes
                        // while the object stays room-aligned
                        const float turn = route == 2 ? float(M_PI) / 4.0f : 0.0f;
                        if (k == &kBed) { Box g = truth; g.yaw += turn; rt = route_drive_turn(g); }
                        else
                        {   // the chair beside the bed's route: the same route, a chair placed 1.6 m ahead and 1 m to the left
                            Box bed = draw_box(kBed, wr, Eigen::Vector2f(0.0f, 0.0f));
                            bed.yaw += turn;
                            rt = route_drive_turn(bed);
                            const Eigen::Vector2f fw(std::cos(rt[0].th), std::sin(rt[0].th)), lf(-fw.y(), fw.x());
                            const Eigen::Vector2f c = Eigen::Vector2f(rt[0].x, rt[0].y) + 1.6f * fw + 1.0f * lf;
                            truth = Box{c, truth.yaw, k->w, k->h, k->H};
                        }
                    }
                    else rt = route_spin(truth, k == &kBed ? 3.0f : 1.6f, ph(wr));
                    for (const Engine e : {Engine::NEW, Engine::OLD, Engine::NOMOT})
                    {
                        if (k_tau != 1.0f and e != Engine::NEW) continue;   // the controls do not read the engine's τ
                        // birth on routes A / A45; routes B / B0 grade the update (the object is seeded on its first view)
                        const auto r = run(*k, truth, rt, true, e, 77 + s, route == 0 or route == 2);
                        auto& a = agg[int(e)];
                        ++a.n; a.frames += r.frames;
                        if (not r.born) continue;
                        ++a.born; a.upd += r.updates; a.us += r.upd_us;
                        for (int d = 0; d < 6; ++d) { a.nees[d] += r.nees[d]; a.all[d].push_back(r.nees[d]); }
                        if (std::ranges::any_of(r.nees, [](double x) { return x > 10.83; }))
                        {
                            ++a.wild;
                            if (g_print_wild)   // --print-wild (REPORT ONLY, I-B): which seed, how it ran away
                                std::printf("    wild %s %s %s seed %d: NEES cx %.1f cy %.1f w %.1f h %.1f yaw %.1f | largest move %.3f m at k=%d, "
                                            "max GN iters %d, J<0 %s\n", rname[route], k->tag, name(e), s, r.nees[0], r.nees[1], r.nees[3],
                                            r.nees[4], r.nees[5], r.max_step, r.max_step_k, r.max_gn, r.j_negative ? "yes" : "no");
                        }
                    }
                }
                g_unbounded_fov = fov_was;
                std::printf("\n== route %s  %-5s  engine tau_eff = %.1f x measured\n", rname[route], k->tag, k_tau);
                for (const Engine e : {Engine::NEW, Engine::OLD, Engine::NOMOT})
                {
                    const auto& a = agg[int(e)];
                    if (a.n == 0) continue;
                    std::printf("  %-5s born %3d/%d  updates/run %.1f (of %.1f detected frames)  update %.0f us",
                                name(e), a.born, a.n, a.born ? double(a.upd) / a.born : 0.0, double(a.frames) / a.n,
                                a.upd ? a.us / a.upd : 0.0);
                    std::printf("  NEES/DOF:");
                    for (int d = 0; d < 6; ++d) std::printf(" %s %.2f", dof[d], a.born ? a.nees[d] / a.born : 0.0);
                    std::printf("   runs with a NEES > 10.83: %d", a.wild);
                    // re-review 2 (I-B): the MEDIAN beside the mean — a mean carried by a few runaways is not a bias
                    std::printf("   median:");
                    for (int d = 0; d < 6; ++d)
                    {
                        auto v = a.all[d];
                        if (v.empty()) { std::printf(" -"); continue; }
                        std::ranges::nth_element(v, v.begin() + v.size() / 2);
                        std::printf(" %s %.2f", dof[d], v[v.size() / 2]);
                    }
                    std::printf("\n");
                }
                if (k_tau != 1.0f) continue;
                const auto& nw = agg[int(Engine::NEW)];
                const auto& ol = agg[int(Engine::OLD)];
                const auto& nm = agg[int(Engine::NOMOT)];
                if (route == 0 or route == 2) CHECK(nw.born >= (95 * N) / 100);   // (1) NEW births from moving frames
                if (route == 0 and k == &kBed) { keep = agg; old_fails_1 = ol.born < (95 * N) / 100; }
                // ⚠ route B (--spin) is the KNOWN-FAILING ctest (BB2 round 2, no bound moved): task-BB2-report.md Round 2, N1.
                for (const int d : {0, 1, 5})                                     // (2) NEW calibrated, BOTH sides
                    CHECK(nw.born > 0 and (g_continuous ? in_band(nw, d) : not_over(nw, d)));
                // ⚠ the SHIPPED split (default, round 3/4) keeps BASE's update (gate + MotionCm), which starves the update on moving frames and is
                //   UNDER-confident by design (route A chair yaw 0.03): the split is graded one-sided — never over-confident. The
                //   two-sided band grades the continuous path (--continuous, ctest motion_weight_continuous_quick).
                for (const int d : {3, 4})                                        // (2') size: never over-confident (review N1)
                    CHECK(nw.born > 0 and not_over(nw, d));
                for (const int d : {0, 1, 5})                                     // (3) the controls: NOMOT out of the band
                    if (nm.born > 0 and not in_band(nm, d)) nomot_fails = true;
            }
    }
    if (not g_spin)
    {
        // The test bites: the old gate fails acceptance (1) (CHECKed). NOMOT leaving the band is REPORT ONLY (re-review 3, m-3): its
        // bite was shown to come from extent runaways at the GN iteration cap (task-BB2-report.md R3.6), not from the timing
        // model, so it is not evidence about the motion variance and must not go red when that cap is fixed.
        CHECK(old_fails_1);
        std::printf("\ncontrols: OLD fails (1) %s; NOMOT leaves the band %s\n", old_fails_1 ? "yes" : "NO", nomot_fails ? "yes" : "NO");
        std::printf("cost (route A bed, measured tau): camera updates/run NEW %.1f vs OLD %.1f\n",
                    keep[0].born ? double(keep[0].upd) / keep[0].born : 0.0, keep[1].born ? double(keep[1].upd) / keep[1].born : 0.0);
    }
    std::printf(bad ? "FAILED (%d)\n" : "ALL PASS\n", bad);
    return bad ? 1 : 0;
}
