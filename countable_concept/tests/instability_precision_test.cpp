// instability_precision_test — spec docs/superpowers/specs/2026-12-14-instability-raises-look-value-design.md (rev 1), red first.
//
// Every case runs the SAME scene twice: BASE (the engine before GF2: two-way move posterior, one move slab that frees the size, no
// capped-update term, no learned noise scale, the centre-only association gate) and GF2 (all of rev 1). The BASE half is the red
// evidence (it must show the fault), the GF2 half the fix. Bounds are model statements (a Bayes decision at ½, a posterior's own
// standard deviation, a χ² gate), never a measured value plus a margin.
//
//  (1) bed_29: a settled object, then a capped partial view while turning — no "moved" verdict, the size's Q does not grow, the size kept.
//  (2) the robot's tray (z ≈ 0.8, on the body) is not associated to the object.
//  (3) a floor-spanning mask is not associated to a settled object.
//  (4) a swinging object raises the LOGGED λ̂; λ̂ is not applied to R (owner ruling 2026-12-14), so σ and the look are BASE's;
//      the parked σ gap is documented by instability_sigma_parked_known_failing.
//  (5) a stable object is unchanged (λ̂ within its own posterior sd of 1, the offer's gain with it).
//  (6) one freak frame barely moves λ̂, Q or σ.
// Run: ./instability_precision_test   (IP_V=1 for per-frame lines)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "countable_belief.h"
#include "countable_frame_fe.h"
#include "countable_latent_inputs.h"
#include "countable_tracker_cycle.h"
#include "test_scene.h"
#include "../../common/instance_tracker/instance_tracker.h"
#include "../../common/self_body/self_body.h"
#include "../../common/robot_footprint/robot_footprint.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static const bool V = std::getenv("IP_V") != nullptr;

static const rc::test::SceneBox kStand{Eigen::Vector2f(0.84f, 3.89f), 0.0f, 0.50f, 0.51f, 0.62f};
static const Eigen::Vector2f    kRobot(0.83f, 2.24f);
static constexpr double kOutRate = 0.2, kOutSpread = 0.50;
static constexpr float  kSwingM = 0.03f;   // the rocking amplitude: σ_base (one point's noise), far below a move or an outlier   // GF1's π_o and σ_o as gf1_gates_fe_test states them

static CountableBeliefParams params(bool gf2)
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.51f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.62f; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.room_axis_std = 3.0f * 0.017453293f;
    p.volatility_infer = true;
    p.persistent = true;
    p.top_no_float_precision = 10000.0f;
    p.top_no_float_margin_m = 0.02f;
    // the nightstand's [prior.permanence] (common/concept_manifest/nightstand.concept.toml), its replace_share under GF2
    p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;
    p.replace_share          = gf2 ? 0.025f : 1.0f;
    p.frame_outlier_rate     = gf2 ? float(kOutRate) : 0.0f;
    p.frame_outlier_spread_m = gf2 ? float(kOutSpread) : 0.0f;
    p.capped_move_discount   = gf2;
    return p;
}

// A camera frame of `box` from `robot` with white noise σ_base per point (the model's own R — a CALIBRATED generator) plus a fixed
// offset `bias` (one b_cam draw), optionally keeping only the points with x < x_keep (a partial view). ρ = 1: a parked camera.
static CountableFrame frame_of(const rc::test::SceneBox& box, const Eigen::Vector2f& robot, std::mt19937& rng,
                               const Eigen::Vector3f& bias = Eigen::Vector3f::Zero(), float x_keep = 1e9f, float fresh = 0.0f,
                               float rho = 1.0f)
{
    const std::vector<rc::test::SceneBox> boxes{box};
    const Eigen::Vector3f o(robot.x(), robot.y(), 0.945f);
    std::vector<float> el; for (float a = -40.0f; a <= 5.0f; a += 0.4f) el.push_back(a);
    const auto all = rc::test::raycast_scene(o, boxes, {}, true, 0.4f, el, 6.0f);
    const float s = params(false).sigma_base_m;
    std::normal_distribution<float> n(0.0f, s);
    CountableFrame f;
    for (auto p : rc::test::select_near(all, box, 0.0f))
    {
        if (p.x() > x_keep) continue;
        p += bias + Eigen::Vector3f(n(rng), n(rng), n(rng));   // σ_base along every direction, so along the SDF normal too
        f.points.push_back(p);
    }
    f.R.assign(f.points.size(), s * s);
    float zt = 0.0f; for (const auto& p : f.points) zt = std::max(zt, p.z());
    f.z_top_obs = zt;
    f.sig2_cam = {1e-4f, 1e-4f, 4e-4f, 4e-4f, 4e-4f, 4e-4f};
    f.sig2_L = f.sig2_cam;
    f.fresh_cam = {fresh, fresh, 4.0f * fresh, 4.0f * fresh, 4.0f * fresh, fresh};
    f.rho_cam.fill(rho); f.rho_L.fill(rho); f.rho_chain = 1.0f;
    f.sigma_pose = Eigen::Matrix3d::Identity() * 1e-6;
    f.robot_xy = robot;
    return f;
}

// The fitter's per-update sequence (countable_fitter.cpp update_guarded + the GF2 staging), on one belief.
struct Track
{
    CountableBelief b;
    rc::fe::NoiseScale ns;
    bool gf2;
    bool first = true;
    double jump_p = 0.0, w = 1.0;
    Track(const CountableBeliefState& s, bool g) : b(s, params(g)), gf2(g) {}
    void step(CountableFrame f)
    {
        // λ̂ is LOGGED ONLY (Concept.NoiseScaleInR = false, owner ruling 2026-12-14): the update runs at base R
        if (gf2) ns.forget(f.rho_cam[0]);
        const CountableBelief pre = b;
        b.update(f);
        const auto tw = rc::fe::weigh_frame(b, pre, f, first, kOutRate, kOutSpread, [&](const CountableFrame& t) { b = pre; b.update(t); });
        if (gf2) ns.observe(tw.noise, tw.r_noise, f.look_weight, f.noise_scale);
        jump_p = std::isfinite(b.last_jump_p()) ? b.last_jump_p() : 0.0;
        w = tw.w;
        if (V) std::printf("   [%s] conv %d it %d d2 %.2f k %d q %.2f r %.3f w %.3f p_moved %.3g lambda %.3f cx %.4f w %.4f sd_w %.4f om_w %.2f\n", gf2 ? "GF2 " : "BASE",
                           int(b.last_gn_converged()), b.last_gn_iters(), tw.in.d2, tw.in.k, tw.noise.q, tw.r_noise, tw.w, jump_p, ns.lambda(),
                           b.state().cx, b.state().w, std::sqrt(b.covariance()(3, 3)), b.log_volatility()(3));
        first = false;
    }
    double lambda() const { return gf2 ? ns.lambda() : 1.0; }
    double lambda_sd() const { return ns.lambda() / std::sqrt(ns.alpha()); }   // sd of β/α under Gamma(α) on 1/λ (delta method)
};

static double gain_at(const CountableBelief& b)
{
    rc::ai::offer::OfferSensors sn;
    sn.sensor.vfov_rad = 60.0f * float(M_PI) / 180.0f;
    sn.sensor.height_m = 0.945f;
    return b.predicted_gain(rc::ai::offer::Standpoint{kRobot, 0.5f * float(M_PI)}, sn);
}

// An object's track as the countable tracker builds it (countable_tracker_cycle.h track_view's covariance + shape_envelope).
static rc::TrackView track_of(const CountableBelief& b, bool envelope = false)
{
    rc::TrackView t;
    t.id = 1;
    t.xy = {b.state().cx, b.state().cy};
    t.cov = b.covariance().topLeftCorner<2, 2>();
    t.has_cov = true;
    t.shape = rc::countable::trk::shape_envelope(b, t.cov, envelope);
    return t;
}
static rc::TrackerParams tracker(bool gf2)
{
    rc::TrackerParams p;
    p.gate_mahalanobis = 9.0f; p.detection_noise_m = 0.35f; p.nll_cost = true; p.multi_det_per_track = true;
    p.shape_gate = gf2;
    p.shape_edge_var = rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM;
    return p;
}
static bool associated(const rc::TrackView& t, const std::vector<Eigen::Vector3f>& pts, float world, bool gf2)
{
    rc::InstanceTracker tr;
    tr.set_params(tracker(gf2));
    rc::DetectionView d;
    Eigen::Vector3f c = Eigen::Vector3f::Zero();
    for (const auto& p : pts) c += p;
    c /= float(pts.size());
    d.xy = c.head<2>(); d.slice_index = 0; d.pts = &pts; d.world_fraction = world;
    const auto res = tr.update({t}, {d}, true);
    return res.assignment[0] == 0;
}

int main(int argc, char** argv)
{
    const bool sigma_only = argc > 1 and std::string(argv[1]) == "sigma";
    const CountableBeliefState seed{0.84f, 3.89f, 0.62f, 0.50f, 0.51f, 0.0f};
    const Eigen::Vector3f bias(0.006f, -0.004f, 0.003f);   // one b_cam draw (fixed while parked)

    // ── (1) bed_29: capped partial view while turning ─────────────────────────────────────────────────────────────────────────
    struct Out1 { double p_max, dw_om, w_err, sd_w; };
    const auto bed29 = [&](bool gf2, Track* keep)
    {
        Track t(seed, gf2);
        std::mt19937 rng(7);
        for (int k = 0; k < 12; ++k) t.step(frame_of(kStand, kRobot, rng, bias));
        const auto om0 = t.b.log_volatility();
        // the partial view while turning: the left 40 % of the object, the cloud dragged 0.12 m by the turn, ego-motion on; the
        // damped GN is capped at one step (the frame's fit does not converge)
        CountableBeliefParams pc = params(gf2); pc.gn_iters_max = 1;
        t.b.set_params(pc);
        double p_max = 0.0;
        for (int k = 0; k < 4; ++k)
        {
            // the left 0.30 m of the 0.50 m object, the cloud dragged 0.30 m by the turn's latency (≈ 10° at 1.6 m: 60°/s × 150 ms)
            const float drag = 0.30f, keep = 0.30f;
            t.step(frame_of(kStand, kRobot, rng, bias + Eigen::Vector3f(drag, 0.0f, 0.0f), kStand.c.x() - kStand.w / 2 + keep));
            p_max = std::max(p_max, t.jump_p);
        }
        t.b.set_params(params(gf2));
        const auto om1 = t.b.log_volatility();
        if (keep) *keep = t;
        return Out1{p_max, double(om1(3) - om0(3)), double(t.b.state().w - kStand.w), std::sqrt(double(t.b.covariance()(3, 3)))};
    };
    {
        const Out1 base = bed29(false, nullptr), g = bed29(true, nullptr);
        std::printf("(1) bed_29 capped partial view: max P(moved) BASE %.3g GF2 %.3g ; d omega_w BASE %+.2f GF2 %+.2f ; "
                    "w error BASE %+.3f (sd %.3f) GF2 %+.3f (sd %.3f)\n", base.p_max, g.p_max, base.dw_om, g.dw_om, base.w_err, base.sd_w,
                    g.w_err, g.sd_w);
        CHECK(base.p_max > 0.5);                       // red: BASE reads the capped partial view as a move
        CHECK(g.p_max < 0.5);                          // GF2: no "moved" verdict (Bayes decision at ½)
        CHECK(g.dw_om < base.dw_om);                   // the size's Q does not grow as BASE's does
        CHECK(std::abs(g.w_err) < 3.0 * g.sd_w);       // the size kept, inside its own honest 3σ
    }

    // ── (2) the robot's tray is not associated ────────────────────────────────────────────────────────────────────────────────
    {
        // the plate strip the ZED's bottom rows graze (common/self_body/self_body.h: y ∈ [0.156, 0.230] across the body), z 0.79–0.80
        const rc::RobotFootprint body = rc::RobotFootprint::shadow();
        std::vector<Eigen::Vector3f> tray_robot, tray_room;
        for (float x = -0.20f; x <= 0.20f; x += 0.02f)
            for (float y = 0.156f; y <= 0.230f; y += 0.0075f)
            {
                const float z = 0.79f + 0.01f * (y - 0.156f) / 0.074f;
                tray_robot.emplace_back(x, y, z);
                tray_room.emplace_back(kRobot.x() + x, kRobot.y() + y, z);   // robot facing +y (the room's +y)
            }
        const float f = rc::self_body::world_fraction(body.polygon(), tray_robot, 0.03f);
        {   // the update side: the same tray points in an update frame are owned by the body — R/P(world), the inside ones dropped
            std::vector<Eigen::Vector3f> pts = tray_robot;
            std::vector<float> R(pts.size(), 9e-4f);
            const int on = rc::self_body::weigh_update_points(pts, R, body.polygon(), 0.03f,
                                                              [](const Eigen::Vector3f& p) { return Eigen::Vector2f(p.x(), p.y()); });
            std::printf("(2) self-body in updates: %d of %zu tray points on the body, %zu kept\n", on, tray_robot.size(), pts.size());
            CHECK(2 * on > int(tray_robot.size()));   // most of the tray is the body (P(world) < ½)
        }
        // the track the tray met on tourDYw_p2: bed_29 after its misfire — a bed-sized box 1.2 m ahead, its centre σ 0.7–0.95 m
        const CountableBeliefState bed{kRobot.x(), kRobot.y() + 1.2f, 0.50f, 1.60f, 2.00f, 0.0f};
        const CountableBelief bb(bed, params(true));
        const auto wide = [&](bool gf2, bool envelope = false)
        {
            rc::TrackView t;
            t.id = 1; t.xy = {bed.cx, bed.cy}; t.has_cov = true;
            t.cov = Eigen::Vector2f(0.95f * 0.95f, 0.70f * 0.70f).asDiagonal();
            t.shape = rc::countable::trk::shape_envelope(bb, t.cov, envelope);
            return associated(t, tray_room, f, gf2);
        };
        const bool a_base = wide(false), a_gf2 = wide(true);
        const bool a_env = wide(true, true);   // spec 2026-12-25 §6 U1: the envelope (shape_envelope_bbox on) must not associate it either
        std::printf("(2) tray (world fraction %.2f): associated BASE %d GF2 %d envelope %d\n", f, int(a_base), int(a_gf2), int(a_env));
        CHECK(not a_env);
        CHECK(a_base);      // red: the centre gate alone takes it (its centre is 1.0 m from the track's, the track's σ ~0.8 m)
        CHECK(not a_gf2);
    }

    // ── (3) a floor-spanning mask is not associated to a settled object ───────────────────────────────────────────────────────
    {
        std::vector<Eigen::Vector3f> floor;
        for (float x = -1.5f; x <= 1.5f; x += 0.05f)
            for (float y = -1.0f; y <= 1.0f; y += 0.05f) floor.emplace_back(kStand.c.x() + x, kStand.c.y() + y, 0.005f);
        bool a[2], a_env = true;
        for (const bool gf2 : {false, true})
        {
            Track t(seed, gf2);
            std::mt19937 rng(11);
            for (int k = 0; k < 12; ++k) t.step(frame_of(kStand, kRobot, rng, bias));
            a[gf2] = associated(track_of(t.b), floor, 1.0f, gf2);
            if (gf2) a_env = associated(track_of(t.b, true), floor, 1.0f, gf2);   // spec 2026-12-25 §6 U1: shape_envelope_bbox on
        }
        std::printf("(3) floor-spanning mask centred on the object: associated BASE %d GF2 %d envelope %d\n", int(a[0]), int(a[1]), int(a_env));
        CHECK(not a_env);
        CHECK(a[0]);        // red: the centre gate alone takes it
        CHECK(not a[1]);
    }

    // ── (4) a swinging object gains σ and look value; (5) a stable one is unchanged ───────────────────────────────────────────
    {
        struct R { double lambda, lambda_sd, sd_w, gain, nees_w; };   // sd_w / nees_w: of cx here (the rocking DOF)
        const auto run = [&](bool gf2, bool swing)
        {
            Track t(seed, gf2);
            std::mt19937 rng(23);
            double nees = 0.0; int n = 0;
            const float A = kSwingM;
            for (int k = 0; k < 40; ++k)
            {
                rc::test::SceneBox b = kStand;
                if (swing) b.c.x() += A * std::sin(0.5f * float(M_PI) * float(k));   // the object rocks: ±A, period 4 frames
                t.step(frame_of(b, kRobot, rng, bias));   // parked (ρ = 1, no ego-motion): the robot watches it rock
                if (k >= 20) { const double e = t.b.state().cx - b.c.x(); nees += e * e / t.b.covariance()(0, 0); ++n; }
            }
            return R{t.lambda(), t.lambda_sd(), std::sqrt(double(t.b.covariance()(0, 0))), gain_at(t.b), nees / n};
        };
        const R bs = run(false, true), gs = run(true, true), bst = run(false, false), gst = run(true, false);
        std::printf("(4) swing: lambda %.2f (sd %.2f) ; sd_cx BASE %.4f GF2 %.4f ; gain BASE %.4f GF2 %.4f nats ; NEES_cx BASE %.1f GF2 %.1f\n",
                    gs.lambda, gs.lambda_sd, bs.sd_w, gs.sd_w, bs.gain, gs.gain, bs.nees_w, gs.nees_w);
        std::printf("(5) stable: lambda %.3f (sd %.3f) ; sd_cx BASE %.4f GF2 %.4f ; gain BASE %.4f GF2 %.4f nats ; NEES_cx BASE %.2f GF2 %.2f\n",
                    gst.lambda, gst.lambda_sd, bst.sd_w, gst.sd_w, bst.gain, gst.gain, bst.nees_w, gst.nees_w);
        if (sigma_only)
        {   // KNOWN FAILING — documents the PARKED GAP (spec rev 3): nothing in the model widens σ for an object the parked robot
            // watches rock. λ̂ notices (logged), but it is not applied to R (owner ruling 2026-12-14), and even applied it would scale
            // only the per-point R (averaged away by the Woodbury common mode) and fresh_cam (0 parked); the persistent b_cam floor
            // holds σ. The model statement that should hold: σ_cx covers the motion the robot watched, its rms A/√2.
            CHECK(gs.sd_w >= double(kSwingM) / std::sqrt(2.0));
            std::printf(bad ? "FAILED (%d)\n" : "instability sigma OK\n", bad);
            return bad ? 1 : 0;
        }
        CHECK(gs.lambda - 1.0 > 3.0 * gs.lambda_sd);   // the swing raises the LOGGED λ̂ beyond its own 3 sd
        // λ̂ is logged only: the posterior and the look's value are BASE's (the three-way split does not fire on a ±σ rocking)
        CHECK(std::abs(gs.sd_w / bs.sd_w - 1.0) < 3.0 * gs.lambda_sd / gs.lambda);
        // (5) the stable object: σ and the look's value move by less than the λ̂ posterior's own relative spread allows (3/√α).
        // λ̂ itself is NOT asserted ≈ 1: the engine's R carries more than this generator's σ_base, and BASE's own NEES_cx says so.
        const double rel = 3.0 * gst.lambda_sd / gst.lambda;
        CHECK(std::abs(gst.sd_w / bst.sd_w - 1.0) < rel);
        CHECK(std::abs(gst.gain - bst.gain) < rel * std::abs(bst.gain) + rel * std::abs(gs.gain - gst.gain));
    }

    // ── (6) one freak frame barely moves λ̂, Q or σ ────────────────────────────────────────────────────────────────────────────
    {
        struct R6 { double w, p, l0, l1, sd0, s0, s1, dom; };
        const auto run = [&](bool gf2)
        {
            Track t(seed, gf2);
            std::mt19937 rng(31);
            for (int k = 0; k < 20; ++k) t.step(frame_of(kStand, kRobot, rng, bias));
            const double l0 = t.lambda(), sd0 = t.lambda_sd(), s0 = std::sqrt(double(t.b.covariance()(0, 0)));
            const auto om0 = t.b.log_volatility();
            t.step(frame_of(kStand, kRobot, rng, bias + Eigen::Vector3f(0.30f, 0.0f, 0.0f)));   // a mask bleeding 0.30 m onto a neighbour
            const auto om1 = t.b.log_volatility();
            return R6{t.w, t.jump_p, l0, t.lambda(), sd0, s0, std::sqrt(double(t.b.covariance()(0, 0))),
                      double((om1 - om0).cwiseAbs().maxCoeff())};
        };
        const R6 b6 = run(false), g6 = run(true);
        std::printf("(6) freak frame: P(moved) BASE %.3g GF2 %.3g ; GF2 inlier weight %.3g ; lambda %.3f -> %.3f (sd %.3f) ; "
                    "sd_cx BASE %.4f -> %.4f GF2 %.4f -> %.4f ; max |d omega| BASE %.2f GF2 %.2f\n", b6.p, g6.p, g6.w, g6.l0, g6.l1, g6.sd0,
                    b6.s0, b6.s1, g6.s0, g6.s1, b6.dom, g6.dom);
        CHECK(b6.p > 0.5);                                   // red: BASE calls the one bleeding frame a move
        CHECK(g6.p < 0.5);                                   // GF2: an outlier
        CHECK(std::abs(g6.l1 - g6.l0) < g6.sd0);             // λ̂ moves less than its own sd
        CHECK(g6.dom < b6.dom);                              // Q moves less than BASE's
        CHECK(std::abs(g6.s1 / g6.s0 - 1.0) < 3.0 * g6.sd0 / g6.l0);   // σ inside λ̂'s relative spread
    }

    std::printf(bad ? "FAILED (%d)\n" : "instability_precision_test OK\n", bad);
    return bad ? 1 : 0;
}
