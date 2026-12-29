// staged_class_fit_test <manifest> [--offset-sd 1.5] — the synthetic-fit gate of a staged class (class-card generation, Task 4).
//
// A class card is USABLE when the robot's own countable engine can fit an instance of it: one birth, and an estimate whose error is
// consistent with the covariance the engine reports. This builds ONE synthetic instance, runs the agent's own tracker cycle
// (trk::run_cycle, as tracker_replay_test does) and belief on views of it, and scores the final belief.
//
// Truth. Every graded size dim (w = footprint, h = depth, H = height) is the class prior's mean + k·sd (k = --offset-sd, default 1.5),
// so the prior is neither exactly right nor wildly wrong. The truth's SHAPE is the manifest's own [[shape.part]] table laid on that
// box (rc::ai::parts::carve_parts), yaw 0, back = +y. (The shape is the class's, not independent of it: this gate checks that the
// engine and the class card are consistent and usable, not that the card describes the real object.)
// Views. >= 30 looks, a camera orbiting the object (1 s apart, so the detector's look ACF treats them as independent), always facing
// it. Each view is the object's surface points (3 cm grid, every face of every part) that (a) the first hit of the ray from the camera
// reaches (a face hidden behind the object or behind another part is NOT in the view: a real camera could not see it), (b) fall
// inside the image. Every point carries N(0, sigma_base) noise, the model's own assumed observation noise (without noise the posterior
// error is ~0 and the NEES is degenerate-low).
// Births. The tracker's birth hook is counted; every seed needs exactly 1.
// Convergence. The persistent path's damped Gauss-Newton stops at 25 steps. A capped update is REPORTED, not blocking (owner ruling 12-28, second one,
// made after the bathroom vanity's card failed on it: 4 of 20 seeds, one update each): the solver is the engine's, and the engine keeps the PRIOR
// covariance for such an update (persistent_engine.h, F1 round 9 b), so the frame is not counted as absorbed. Until then any capped update failed the gate.
// Gate (owner ruling 12-28): what the CARD controls. In every seed one birth and a belief; and per size dim the RMS error over the
// seeds below the prior's own error |k sd|: the fit must bring the size closer to the truth than the card's mean already was. A comparison, no limit
// to tune; it needs k != 0.
// REPORTED, not blocking: calibration, which is the ENGINE's. ANEES over kSeeds noise seeds: with e = (w, h, H)_est - truth and Sigma the belief's
// covariance block, the SUM of e' Sigma^-1 e over N seeds is chi2(3N) if calibrated, per dim the sum of z^2 is chi2(N); printed against the two-sided
// 95 % band. The last line gives the worst dim's sqrt(mean z^2): the real error in units of the error the belief claims. The developer sees it.
// Until 12-28 the band was the gate; the frozen engine's own hand-made classes fail it.
// The measurements carry the shared errors the engine is TOLD, staged as the fitter does (rc::persistent_latent_inputs, rc::rho_camera on the
// viewpoint separation, rho_chain): b_cam is generated as the AR(1) process those per-update rhos imply, b_k = rho_k b_(k-1) + sqrt(1 - rho_k^2)
// sd e_k; the pose-chain error e is persistent (the pose is the odometry here, c = 0, rho_chain = 1). Ego-motion (fresh) is zero: captures at rest.
// The camera's shape misfit s_cam (the class's [shape].layer_spread_m) is staged too: one uniform draw per object (12-28: without it a card that declares a
// spread was tested on an object that has none, and the engine's honest extra variance read as a miscalibration).
// --half-arc: the camera on a 180 deg arc facing the front (the robot's side), the back never seen.
// A class that hangs (12-28): the birth band and the truth are the body's, [H - e, H]. The engine holds the own height e at the class constant; the truth's is
// wrong by the same k sd as every other size when the card states its spread ([model.geometry] extent_std_m), so the gate meets an object taller than the
// constant. Its underside is seen. A class that rests on another object is refused: no support is staged here.
// Run under LANG=es_ES.UTF-8 like the agent. Exits non-zero with the reason on failure.
#include <algorithm>
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <Eigen/Dense>
#include "countable_own_height.h"
#include "countable_belief.h"
#include "countable_birth_seed.h"
#include "countable_config.h"
#include "countable_latent_inputs.h"
#include "countable_tracker_cycle.h"
#include "ai_belief/parts_geometry.h"
#include "manifest_toml.h"
#include <genericworker.h>
#include "beam_fixture.h"

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
using namespace rc;
namespace fs = std::filesystem;
namespace trk = rc::countable::trk;
namespace ts = rc::test;

static int fail(const std::string& why) { std::printf("staged_class_fit_test FAILED: %s\n", why.c_str()); return 1; }

// The class's belief parameters, as the agent's fitter builds them (cf. sourced_prior_acceptance_test::params).
static CountableBeliefParams belief_params(const rc::CountableConfig& c)
{
    CountableBeliefParams p;
    p.sigma_base_m = c.ai2_sigma_base_m;
    p.prior_footprint_m = c.ai2_prior_footprint_m; p.prior_footprint_std = c.ai2_prior_footprint_std;
    p.prior_depth_m = c.ai2_prior_depth_m; p.prior_depth_std = c.ai2_prior_depth_std;
    p.prior_height_m = c.ai2_prior_height_m; p.prior_height_std = c.ai2_prior_height_std;
    p.plaus_height_min = c.plaus_height_min; p.plaus_height_soft = c.plaus_height_soft;
    p.wall_flush_prior = 0.0f;   // a free-standing instance in the room's middle
    p.room_axis_std = c.ai2_room_axis_std_deg * 0.017453293f;
    p.volatility_infer = c.ai2_volatility_infer;
    p.move_rate_per_day = c.move_rate_per_day; p.move_scale_m = c.move_scale_m; p.move_scale_rad = c.move_scale_rad;
    p.set_span(c.birth_span());
    p.shape_parts = c.shape_parts; p.solid_parts = c.solid_parts; p.shape_proportions = c.shape_proportions;
    p.layer_spread_m = c.layer_spread_m;
    p.persistent = c.lidar_measures_on_gated;
    p.beam = ts::test_beam_config();   // camera-only frames: no beam rays are staged
    return p;
}

// SpecificWorker::fill_core_params, for the numbers the birth decision reads.
static trk::CoreParams core_params(const rc::CountableConfig& c, const CountableBeliefParams& plaus)
{
    trk::CoreParams p;
    p.concept_class = c.concept_class;
    p.gate_mahalanobis = c.tracker_gate_mahalanobis; p.gate_fallback_m = c.tracker_gate_fallback_m; p.detection_noise_m = c.tracker_detection_noise_m;
    p.birth_frames = float(c.tracker_birth_frames); p.birth_min_sep_m = c.tracker_birth_min_sep_m;
    p.look_acf = c.look_acf;
    p.birth_fusion = c.birth_fusion; p.birth_fusion_gain = c.birth_fusion_gain; p.birth_fusion_mass_ref = c.birth_fusion_mass_ref;
    p.filter_enabled = c.countable_filter_enabled; p.filter_log = false; p.pmb = c.pmb_birth(); p.self_body = c.birth_self_body;
    p.plaus = plaus;
    p.plaus.plaus_aspect_scale = c.plaus_aspect_scale; p.plaus.plaus_size_scale = c.plaus_size_scale; p.plaus.plaus_fe_ref = c.plaus_fe_ref;
    p.plaus.plaus_fe_scale = c.plaus_fe_scale;
    p.periph_ref = c.ai2_periph_ref; p.absence_range_ref_m = c.existence_absence_range_ref_m; p.absence_range_power = c.existence_absence_range_power;
    p.birth_width_m = c.tracker_birth_width_m; p.birth_depth_m = c.tracker_birth_depth_m;
    const auto span = c.birth_span();   // as the agent's birth_band()
    p.band_z0 = span.hangs() ? span.z0(c.ai2_prior_height_m) : 0.0f; p.band_z1 = span.hangs() ? c.ai2_prior_height_m : c.tracker_birth_height_m;
    p.frag_enabled = c.birth_frag_enabled; p.frag_cell_m = c.birth_frag_cell_m; p.frag_max_pts = c.birth_frag_max_pts; p.frag_delta_ms = c.birth_frag_delta_ms;
    p.admit_plausibility = c.birth_admit_plausibility;
    p.prior_footprint_m = c.ai2_prior_footprint_m; p.prior_depth_m = c.ai2_prior_depth_m;
    p.recall_pi_move = c.recall_pi_move; p.recall_log_prior_new = c.recall_log_prior_new;
    p.merge_overlap = c.tracker_merge_overlap; p.merge_clutter_rate = c.merge_clutter_rate; p.merge_split_prob = c.tracker_merge_split_prob;
    p.merge_log_prior_two = c.tracker_merge_log_prior_two;
    // engine-v2.7: what the agent's fill_core_params sets for every class (the gate must test the engine the new agent will run on)
    p.shape_gate = true; p.shape_edge_var = rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM; p.shape_envelope_bbox = true;
    p.one_question = c.tracker_one_question;
    return p;
}

struct TestInst
{
    struct Model { CountableBeliefState s; const CountableBeliefState& state() const { return s; } } model;
    std::string node_name;
    std::shared_ptr<replay::Writer> replay;
    CountableBelief ai2_belief;
    bool ai2_initialized = false;
    int matched_frames = 0;
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;
    std::vector<int> assigned_mask_idxs;
    rc::countable::OwnHeight own_height;   // a hanging class that states the spread of its own height: learned, as the fitter does
};

// Seeds: a COMPUTE CHOICE (20 independent noise draws, ~0.1-0.5 s each), not a model number. Calibration is the AVERAGE NEES over them: the sum of N
// per-seed NEES is chi2(3N) when the engine is calibrated (per dim chi2(N)), a far sharper test than one draw, whose chi2(3) band accepts a
// covariance 4x too small or 10x too large.
constexpr int kSeeds = 20;

struct Res { int born_at = 0; double own_e = 0.0, own_var = 0.0; Eigen::Vector3d e = Eigen::Vector3d::Zero(); Eigen::Matrix3d C = Eigen::Matrix3d::Identity(); int births = 0, updates = 0, unconverged = 0, points = 0; bool first_capped = false; std::string fail_msg, note; };   // note: reported, not a failure

// chi2 quantile, EXACT up to the bisection: P(k/2, x/2) = the regularized lower incomplete gamma by its power series
// x^a e^-x / Gamma(a+1) * (1 + x/(a+1) + x^2/((a+1)(a+2)) + ...), inverted by bisection to 1e-12. THE 95 % BAND (p = 0.025 / 0.975) IS A COVERAGE CHOICE.
static double gamma_p(double a, double x)
{
    if (x <= 0.0) return 0.0;
    double term = 1.0 / a, sum = term;
    for (int n = 1; n < 100000 and std::abs(term) > 1e-16 * std::abs(sum); ++n) { term *= x / (a + n); sum += term; }
    return sum * std::exp(a * std::log(x) - x - std::lgamma(a));
}
static double chi2_quantile(int k, double p)
{
    double lo = 0.0, hi = 10.0 * k + 100.0;
    for (int i = 0; i < 200; ++i)
    {
        const double mid = 0.5 * (lo + hi);
        (gamma_p(0.5 * k, 0.5 * mid) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

int main(int argc, char** argv)
{
    std::setlocale(LC_ALL, "");
    if (argc < 2) return fail("usage: staged_class_fit_test <path-to-<class>.concept.toml> [--offset-sd 1.5] [--half-arc]");
    const fs::path path = fs::absolute(argv[1]);
    double offset_sd = 1.5;
    bool half_arc = false;
    for (int i = 2; i < argc; ++i)
        if (std::string_view(argv[i]) == "--half-arc") half_arc = true;
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string_view(argv[i]) == "--offset-sd")
        {
            const std::string_view a = argv[i + 1];
            if (std::from_chars(a.data(), a.data() + a.size(), offset_sd).ec != std::errc{}) return fail("--offset-sd is not a number");
        }
    const std::string cls = path.filename().string().substr(0, path.filename().string().find('.'));
    try
    {
        // ── the class config, loaded by the agent's own loader from a sandbox with the agent's relative layout ──
        const fs::path repo = fs::path(REPO_DIR), staged = path.parent_path();
        fs::path cfgfile = staged / "etc" / "config.toml";
        const fs::path box = fs::temp_directory_path() / ("staged_fit_" + cls + "_" + std::to_string(::getpid()));
        const fs::path agent = box / (cls + "_concept");
        fs::remove_all(box);
        fs::create_directories(agent / "etc");
        fs::create_directories(box / "common" / "concept_manifest");
        if (not fs::exists(cfgfile)) cfgfile = repo / (cls + "_concept") / "etc" / "config.toml";   // the hand-made class's own config
        if (not fs::exists(cfgfile)) return fail("no etc/config.toml for " + cls);
        fs::copy_file(path, box / "common" / "concept_manifest" / (cls + ".concept.toml"));
        for (const auto& e : fs::directory_iterator(repo / "common" / "concept_manifest"))   // the measured detector tables
            if (e.path().extension() == ".csv") fs::copy_file(e.path(), box / "common" / "concept_manifest" / e.path().filename());
        fs::copy_file(cfgfile, agent / "etc" / "config.toml");
        fs::current_path(agent);
        ConfigLoader cl;
        cl.load("etc/config.toml");
        const rc::CountableConfig cfg = rc::load_countable_config(cl);
        fs::current_path(box);
        fs::remove_all(box);

        const CountableBeliefParams bp = belief_params(cfg);
        if (cfg.birth_span().rests_on()) return fail("the class rests on another object: this gate stages no support");
        const bool hangs = cfg.birth_span().hangs();
        // 12-29: a class that attaches to a wall is met AT its wall (half arc only: the lap would walk through it), so the room has its say in
        // the birth, as in the live agent. Without it the mirror's card passed here and gave no birth in 4700 live
        // looks. It does not BLOCK that defect (seen from the side the mirror is still born, late): the looks before the birth are reported.
        const bool on_wall = half_arc and rc::birth_on_wall(cfg);
        const float esd = float(rc::manifest::parse_manifest(path.string()).at_path("model.geometry.extent_std_m").value_or(0.0));
        const trk::CoreParams P = core_params(cfg, bp);
        const float dstd = bp.prior_depth_std > 0.0f ? bp.prior_depth_std : bp.prior_footprint_std;
        const float dmean = bp.prior_depth_m > 0.0f ? bp.prior_depth_m : bp.prior_footprint_m;
        const float tw = bp.prior_footprint_m + float(offset_sd) * bp.prior_footprint_std,
                    th = dmean + float(offset_sd) * dstd, tH = bp.prior_height_m + float(offset_sd) * bp.prior_height_std;
        std::printf("class %s  persistent=%d  parts=%zu  prior w %.3f±%.3f h %.3f±%.3f H %.3f±%.3f  truth w %.3f h %.3f H %.3f (offset %.2f sd)\n",
                    cls.c_str(), int(bp.persistent), bp.shape_parts.size(), bp.prior_footprint_m, bp.prior_footprint_std, dmean, dstd,
                    bp.prior_height_m, bp.prior_height_std, tw, th, tH, offset_sd);
        const float te = bp.vertical_extent_m + float(offset_sd) * esd, tz0 = hangs ? tH - te : 0.0f;   // the truth's own height and underside
        if (hangs) std::printf("hangs: own height starts at %.3f (class spread %.3f), the truth's %.3f, its underside at %.3f\n", bp.vertical_extent_m, esd, te, tz0);
        if (hangs and not (tz0 > 0.0f)) return fail("the hanging truth would reach below the floor");

        // ── the truth: the class's parts on the (tw, th, tH) box at (cx, cy), yaw 0 ──
        const float cx = 0.4f, cy = -0.3f;
        rc::ai::parts::Table T;
        T.parts = bp.shape_parts; T.solid_is_parts = bp.solid_parts;
        std::vector<ts::SceneBox> truth;
        for (const auto& q : rc::ai::parts::carve_parts(tw, th, tH, T, tz0))
            truth.push_back({Eigen::Vector2f(cx + q.cx, cy + q.cy), 0.0f, q.sx, q.sy, q.z1, q.z0});

        const auto run_seed = [&](unsigned seed, Res& r) -> bool
        {
        const auto bad = [&r](const std::string& w) { r.fail_msg = w; return false; };   // recorded, printed per seed: the run goes on to the other seeds
        // ── views ──
        constexpr int kViews = 72;                 // >= 30
        constexpr float kPi = 3.14159265f;
        // full: a lap, 5 deg apart, starting in front (-y). half: a 180 deg arc on the FRONT side (y < cy), the way the robot sees the object
        // from where it drives; the back (+y, the wall side) is never in view.
        const auto ang = [&](int k) { return half_arc ? -kPi + kPi * (float(k) + 0.5f) / float(kViews) : 2.0f * kPi * float(k) / float(kViews) - 0.5f * kPi; };
        constexpr float kCamZ = 1.0f, kOrbit = 2.5f, kGrid = 0.03f;   // camera height / orbit radius: a hand-held ZED-like mount (a choice)
        std::mt19937 gen(1000u + seed);            // the noise seed: reproducible per seed
        std::normal_distribution<float> noise(0.0f, bp.sigma_base_m), unit(0.0f, 1.0f);
        std::mt19937 gen_low(seed + 104729u);   // its own generator: a class that stands sees the same noise as before
        const auto normal01 = [&](std::mt19937& g) { return unit(g); };
        const auto view_of = [&](int k) -> trk::SliceIn
        {
            const float a = ang(k);
            ts::Camera cam;
            cam.pos = Eigen::Vector3f(cx + kOrbit * std::cos(a), cy + kOrbit * std::sin(a), kCamZ);
            cam.heading = std::atan2(cy - cam.pos.y(), cx - cam.pos.x());
            trk::SliceIn s;
            s.index = 0; s.label = cfg.concept_class; s.confidence = 0.9f; s.support_ok = true; s.may_fit = true; s.frame_weight = 1.0f;
            // A hanging object is met at eye height, so its underside is seen almost edge on: a face gives points as large as it LOOKS (its cell's area
            // times the cosine), not as many as a face seen frontally. A standing class keeps the uniform looks it was judged on.
            std::uniform_real_distribution<float> keep_u(0.0f, 1.0f);
            const auto add = [&](const Eigen::Vector3f& p, const Eigen::Vector3f& n = Eigen::Vector3f::Zero(), float cell = 0.0f)
            {
                const Eigen::Vector3f d = p - cam.pos; const float dist = d.norm();
                const float hit = ts::first_hit(cam.pos, d / dist, truth, {}, false);
                if (hit < dist - 5e-3f) return;                // something (the object itself) is in front of it
                if (not cam.project(p)) return;                // outside the image
                if (hangs and keep_u(gen_low) >= std::abs(n.dot(d)) / dist * cell / (kGrid * kGrid)) return;
                s.points.push_back(p + Eigen::Vector3f(noise(gen), noise(gen), noise(gen)));
            };
            for (const auto& b : truth)
            {
                const int nx = std::max(2, int(b.w / kGrid)), ny = std::max(2, int(b.h / kGrid)), nz = std::max(2, int((b.H - b.z0) / kGrid));
                const auto fx = [&](int i) { return b.c.x() - 0.5f * b.w + b.w * (float(i) + 0.5f) / float(nx); };
                const auto fy = [&](int j) { return b.c.y() - 0.5f * b.h + b.h * (float(j) + 0.5f) / float(ny); };
                const auto fz = [&](int l) { return b.z0 + (b.H - b.z0) * (float(l) + 0.5f) / float(nz); };
                for (int i = 0; i < nx; ++i) for (int l = 0; l < nz; ++l) for (const float sy : {-1.0f, 1.0f}) add({fx(i), b.c.y() + sy * (0.5f * b.h + 2e-3f), fz(l)}, Eigen::Vector3f::UnitY(), b.w / nx * (b.H - b.z0) / nz);
                for (int j = 0; j < ny; ++j) for (int l = 0; l < nz; ++l) for (const float sx : {-1.0f, 1.0f}) add({b.c.x() + sx * (0.5f * b.w + 2e-3f), fy(j), fz(l)}, Eigen::Vector3f::UnitX(), b.h / ny * (b.H - b.z0) / nz);
                for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) add({fx(i), fy(j), b.H + 2e-3f}, Eigen::Vector3f::UnitZ(), b.w / nx * b.h / ny);
                if (hangs) for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) add({fx(i), fy(j), b.z0 - 2e-3f}, Eigen::Vector3f::UnitZ(), b.w / nx * b.h / ny);   // the underside
            }
            Eigen::Vector3f m = Eigen::Vector3f::Zero();
            for (const auto& p : s.points) m += p;
            if (not s.points.empty()) s.centroid = m / float(s.points.size());
            s.range = (cam.pos - Eigen::Vector3f(cx, cy, 0.0f)).head<2>().norm();
            return s;
        };
        // The persistent-path inputs exactly as the fitter stages them (CountableFitter::stage_persistent, countable_fitter.cpp:329): sig2_cam from
        // rc::persistent_latent_inputs (kZedYoloBoundaryStdM on cx cy H w h, the configured yaw std), rho_cam = rc::rho_camera of the viewpoint
        // SEPARATION beyond the anchor's paid frontier (never hardwired), rho_chain = rho_chain(c, Sigma_pose) with c the localiser's correction.
        // In this harness the pose IS the odometry (c = 0), so rho_chain = 1 and the pose error e is persistent. The camera and the robot are
        // co-located. fresh/run_cam come from LatentView{} = no ego-motion: the captures are taken at rest (a stated simplification).
        // Sigma_pose has no production default (it comes from the graph); this harness DECLARES (1 cm, 1 cm, 0.02 rad) and draws e from it.
        const rc::LatentInputs li = rc::persistent_latent_inputs({bp.common_mode_pos_std, bp.common_mode_size_std, bp.common_mode_yaw_std}, rc::LatentView{});
        const Eigen::Matrix3d sigma_pose = Eigen::Matrix3d(Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal());
        const auto frame_of = [&](const std::vector<Eigen::Vector3f>& pts, const Eigen::Vector3f& robot, float rho_cam, const rc::ai::view::ViewState& view,
                                  const Eigen::Vector2f& dr)
        {
            CountableFrame f;
            f.points = pts;
            f.R.assign(f.points.size(), bp.sigma_base_m * bp.sigma_base_m);
            std::vector<float> zs; for (const auto& p : f.points) zs.push_back(p.z());
            std::ranges::sort(zs);
            f.z_top_obs = zs.empty() ? 0.0f : zs[std::min(zs.size() - 1, std::size_t(0.97 * double(zs.size())))];   // the robust (p97) cloud top, as the agent
            f.sig2_cam = li.sig2_cam; f.sig2_L = li.sig2_L; f.fresh_cam = li.fresh; f.fresh_cam_xy = li.fresh_xy; f.run_cam = li.run_cam;
            f.fresh_L = li.fresh;   // the fitter's default path (cfg bb2_continuous_update off)
            f.sigma_pose = sigma_pose;
            f.rho_cam.fill(rho_cam); f.rho_L.fill(1.0f);   // no Helios SensorModel staged: rho_L = 1, as the fitter
            f.rho_chain = 1.0f;                            // c = 0 (pose = odometry)
            f.chain_dr = dr; f.view = view;
            f.robot_xy = robot.head<2>(); f.camera_xy = f.robot_xy;
            f.mask_error_rate = 0.085;
            return f;
        };

        // ── the run: the agent's tracker cycle, the engine on what it assigns ──
        rc::capture::SceneTime scene;
        scene.set_hardware();
        trk::CycleState st;
        std::unordered_map<std::uint64_t, TestInst> insts;
        std::uint64_t next_id = 100;
        int births = 0, updates = 0, unconverged = 0, last_converged = -1, last_view_points = 0;
        bool first_capped = false;
        struct Hooks
        {
            std::unordered_map<std::uint64_t, TestInst>& insts; const trk::CoreParams& P; std::uint64_t& next_id; int& births;
            const CountableBeliefParams& bp;
            std::vector<trk::InstIn> snapshot() { std::vector<trk::InstIn> v; for (const auto& [id, inst] : insts) v.push_back(trk::inst_in(id, inst)); return v; }
            std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>& last, float room_area_m2)
            { return trk::merge_sweep(insts, last, room_area_m2, P, [&](std::uint64_t, std::uint64_t drop, float) { insts.erase(drop); }); }
            std::vector<TrackView> tracks()
            { std::vector<TrackView> t; for (auto& [id, inst] : insts) { t.push_back(trk::track_view(id, inst, P.shape_envelope_bbox)); inst.assigned_mask_idxs.clear(); } return t; }
            // explain before birth, as the live agent's hook (specificworker_lifecycle.cpp): run_cycle compiles the step out when the hook is
            // missing, and until 12-29 it was: the gate judged every card on an engine that gave birth to an object it already held.
            double p_one(const TrackView& t, const DetectionView& d, std::span<const Eigen::Vector2f> look, const MergeModel& mm) const
            {
                const auto it = insts.find(t.id);
                return it == insts.end() ? std::numeric_limits<double>::quiet_NaN() : trk::p_one_seed(trk::merge_track(it->second, P), d, look, mm, P);
            }
            void on_hold(bool) {}
            void on_tracked(const trk::CycleIn&, const std::vector<DetectionView>& dets, const TrackerResult& res, const std::vector<TrackView>& tracks)
            {
                for (int d = 0; d < int(dets.size()); ++d)
                    if (res.assignment[d] >= 0)
                        if (auto it = insts.find(tracks[res.assignment[d]].id); it != insts.end()) it->second.assigned_mask_idxs.push_back(dets[d].slice_index);
            }
            std::vector<trk::BirthReq> pmb_births(const trk::CycleIn&, const std::vector<DetectionView>&, const TrackerResult&, const std::vector<TrackView>&) { return {}; }
            std::vector<RecallCand> recall() { return {}; }
            std::uint64_t birth(const trk::BirthDecision& d, std::size_t, const std::vector<DetectionView>&)
            {
                if (d.fate != trk::BirthFate::born) return 0;
                const std::uint64_t id = next_id++;
                TestInst t;
                t.node_name = "obj_" + std::to_string(id);
                t.model.s = {d.req.c.x(), d.req.c.y(), bp.prior_height_m, bp.prior_footprint_m, bp.prior_depth_m > 0.0f ? bp.prior_depth_m : bp.prior_footprint_m, 0.0f};
                insts.emplace(id, std::move(t));
                ++births;
                return id;
            }
        } hooks{insts, P, next_id, births, bp};

        // the latents' state across the run: b_cam (an AR(1) process in the per-update rho_cam), the viewpoint bookkeeping, the persistent pose error e
        Eigen::Matrix<float, 6, 1> bcam = Eigen::Matrix<float, 6, 1>::Zero();
        bool b_init = false;
        float blow = 0.0f;
        rc::ai::view::ViewState vstate;
        std::optional<Eigen::Vector2f> prev_cam;
        const Eigen::Vector3f epose(std::sqrt(float(sigma_pose(0, 0))) * unit(gen), std::sqrt(float(sigma_pose(1, 1))) * unit(gen),
                                    std::sqrt(float(sigma_pose(2, 2))) * unit(gen));
        // s_cam, the camera's shape misfit: the object departs from the solid by the class's declared layer spread. One draw per object, uniform over Delta
        // (variance Delta^2/12, rho = 1), as persistent_engine.h carries it. Its own generator: a class without a spread sees the same noise as before.
        Eigen::Matrix<float, 6, 1> scam = Eigen::Matrix<float, 6, 1>::Zero();
        {
            std::mt19937 gs(seed + 7919u);
            std::uniform_real_distribution<float> u(-0.5f, 0.5f);
            for (int d = 0; d < 6; ++d) scam(d) = bp.layer_spread_m[d] * u(gs);
        }
        for (int k = 0; k < kViews; ++k)
        {
            trk::CycleIn in;
            in.cycle = k + 1; in.pkt_valid = true; in.room_id = 1; in.has_polygon = true;
            const float back = on_wall ? cy + 0.5f * th + cfg.wall_standoff_m : 6.0f;   // the wall the class attaches to runs along its back
            in.polygon = {{-6, -6}, {6, -6}, {6, back}, {-6, back}};
            in.frame_id = k + 1; in.stamp_ms = 1'000'000 + 1000ull * std::uint64_t(k); in.new_observation = true;
            trk::SliceIn s = view_of(k);
            const float a = ang(k);
            const Eigen::Vector3f robot(cx + kOrbit * std::cos(a), cy + kOrbit * std::sin(a), 0.0f);
            if (s.points.empty()) return bad("view " + std::to_string(k) + " sees no point of the object");
            last_view_points = int(s.points.size());
            if (on_wall) s.interior_support = rc::wall_birth_support(in.polygon, s.centroid.head<2>(), cfg.ai2_wall_reach_m, rc::wall_mount(cfg));
            in.slices.push_back(s);
            scene.observe_wall(in.stamp_ms);
            trk::CycleEv rec = trk::run_cycle(st, std::move(in), P, scene, hooks, true);
            if (births > 0 and r.born_at == 0) r.born_at = k + 1;
            for (auto& [id, inst] : insts)
                for (const int si : inst.assigned_mask_idxs)
                {
                    const trk::SliceIn* sl = trk::slice_of(rec.in, si);
                    if (not inst.ai2_initialized)
                    {
                        inst.ai2_belief = CountableBelief(inst.model.s, bp);
                        inst.ai2_belief.set_room_interior(Eigen::Vector2f(cx, cy + 3.0f));
                        inst.ai2_initialized = true;
                    }
                    const auto& st0 = inst.ai2_belief.state();
                    const Eigen::Vector2f cam_xy = robot.head<2>(), cen(st0.cx, st0.cy);
                    const Eigen::Vector2f dr = prev_cam ? Eigen::Vector2f(cam_xy - *prev_cam) : Eigen::Vector2f(Eigen::Vector2f::Zero());
                    const rc::ai::view::ViewState staged = rc::ai::view::view_stage(vstate, cam_xy, std::nullopt, dr, cen);
                    float rho = 1.0f;
                    {
                        const rc::ai::view::ViewpointPath sep = rc::ai::view::anchor_separation(staged.a_cam, staged.cam);
                        const Eigen::Vector2f rv = cam_xy - cen; const float zr = rv.norm();
                        if (zr > 0.0f)
                        {
                            const Eigen::Vector2f t(-rv.y() / zr, rv.x() / zr), ux(std::cos(st0.yaw), std::sin(st0.yaw)), uy(-std::sin(st0.yaw), std::cos(st0.yaw));
                            const float w_perp = st0.w * std::abs(ux.dot(t)) + st0.h * std::abs(uy.dot(t));
                            if (w_perp > 0.0f) rho = rc::ai::view::rho_camera(sep, zr, w_perp);
                        }
                    }
                    // b_cam: stationary AR(1), b_k = rho_k b_{k-1} + sqrt(1 - rho_k^2) sd e_k, b_0 ~ N(0, diag sig2_cam) (rho = 1 on the first update)
                    const float inno = b_init ? std::sqrt(std::max(0.0f, 1.0f - rho * rho)) : 1.0f, keep = b_init ? rho : 0.0f;
                    for (int d = 0; d < 6; ++d) bcam(d) = keep * bcam(d) + inno * std::sqrt(li.sig2_cam[d]) * unit(gen);
                    // a hanging object's lower edge has its own detector error: the span between the edges is off by blow, variance 2 sigma_edge^2, same rho
                    if (hangs) blow = keep * blow + inno * std::sqrt(2.0f) * rc::kZedYoloBoundaryStdM * unit(gen_low);
                    b_init = true;
                    // the points as seen with that camera error (an offset, scale and yaw of the object, theta = [cx, cy, H, w, h, yaw]) and the persistent pose error e
                    // (a rotation about the robot and a shift, the lever of the pose chain)
                    const Eigen::Matrix<float, 6, 1> cerr = bcam + scam;
                    std::vector<Eigen::Vector3f> seen;
                    seen.reserve(sl->points.size());
                    const float cb = std::cos(cerr(5)), sb = std::sin(cerr(5)), ce = std::cos(epose(2)), se = std::sin(epose(2));
                    for (const auto& q : sl->points)
                    {
                        const float dx = (q.x() - cx) * (1.0f + cerr(3) / tw), dy = (q.y() - cy) * (1.0f + cerr(4) / th);
                        Eigen::Vector3f v(cx + cerr(0) + cb * dx - sb * dy, cy + cerr(1) + sb * dx + cb * dy, hangs ? tz0 + (cerr(2) - blow) + (q.z() - tz0) * (1.0f + blow / te) : q.z() * (1.0f + cerr(2) / tH));
                        const float rx = v.x() - cam_xy.x(), ry = v.y() - cam_xy.y();
                        v.x() = cam_xy.x() + ce * rx - se * ry + epose(0); v.y() = cam_xy.y() + se * rx + ce * ry + epose(1);
                        seen.push_back(v);
                    }
                    {
                        auto sp = inst.ai2_belief.params().span();
                        std::vector<float> zs; for (const auto& p : seen) zs.push_back(p.z());
                        if (rc::countable::observe_own_height(inst.own_height, sp, std::move(zs), rc::kZedYoloBoundaryStdM, bp.sigma_base_m, rho, 1.0, updates + 1))
                            inst.ai2_belief.set_own_height(sp.extent_m, sp.extent_var);
                    }
                    (void) inst.ai2_belief.update(frame_of(seen, robot, rho, staged, dr));
                    vstate = rc::ai::view::view_commit(staged, true, false, rho, 1.0f, 1.0f);
                    prev_cam = cam_xy;
                    if (updates == 0) first_capped = not inst.ai2_belief.last_gn_converged();
                    ++updates; ++inst.matched_frames;
                    last_converged = inst.ai2_belief.last_gn_converged() ? 1 : 0;
                    unconverged += last_converged == 0;
                    inst.model.s = inst.ai2_belief.state();
                }
        }
        r.births = births; r.updates = updates; r.unconverged = unconverged; r.first_capped = first_capped; r.points = last_view_points;
        if (births != 1) return bad("births = " + std::to_string(births) + ", need exactly 1");
        if (insts.size() != 1) return bad("instances alive = " + std::to_string(insts.size()));
        const auto& inst = insts.begin()->second;
        if (not inst.ai2_initialized or updates < 1) return bad("the born instance was never updated");
        // capped updates: reported next to the seed's errors, not a failure (see Convergence above)
        if (bp.persistent and unconverged > 0) r.note = std::to_string(unconverged) + " of " + std::to_string(updates) + " updates did not converge (25-step cap); first update capped: " + (first_capped ? "yes" : "no");

        const auto& s = inst.ai2_belief.state(); const auto& S = inst.ai2_belief.covariance();
        const int idx[3] = {3, 4, 2};
        const double est[3] = {s.w, s.h, s.H}, tru[3] = {tw, th, tH};
        for (int a = 0; a < 3; ++a)
        {
            r.e(a) = est[a] - tru[a];
            for (int b = 0; b < 3; ++b) r.C(a, b) = S(idx[a], idx[b]);
        }
        const auto sp = inst.ai2_belief.params().span();
        r.own_e = hangs ? sp.extent_m - te : 0.0; r.own_var = sp.extent_var;
        return true;
        };

        std::printf("%s registration, %d seeds, %d views each\n", half_arc ? "half-arc (front side, 180 deg)" : "full orbit", kSeeds, 72);
        double sum_nees = 0.0, sum_z2[3] = {0, 0, 0}, sum_e2[3] = {0, 0, 0}, own_e2 = 0.0, own_z2 = 0.0, own_sum = 0.0;
        int sum_born = 0, tot_births = 0, tot_up = 0, any_first_capped = 0, tot_unconv = 0, n_state = 0, n_fail = 0, n_nostate = 0;
        for (unsigned seed = 0; seed < unsigned(kSeeds); ++seed)
        {
            Res r;
            const bool has_state = run_seed(seed, r);   // false: no usable belief (births != 1, never updated, ...)
            tot_births += r.births; sum_born += r.born_at > 0 ? r.born_at : 72; tot_up += r.updates; tot_unconv += r.unconverged; any_first_capped += r.first_capped;
            if (not r.fail_msg.empty()) ++n_fail;
            if (not has_state) { ++n_nostate; std::printf("  seed %2u: FAILED, no belief: %s\n", seed, r.fail_msg.c_str()); continue; }
            const double nees = r.e.dot(r.C.ldlt().solve(r.e));
            if (not std::isfinite(nees)) { ++n_nostate; ++n_fail; std::printf("  seed %2u: FAILED, non-finite covariance\n", seed); continue; }
            ++n_state; sum_nees += nees;
            own_sum += r.own_e; own_e2 += r.own_e * r.own_e; if (r.own_var > 0.0) own_z2 += r.own_e * r.own_e / r.own_var;
            for (int a = 0; a < 3; ++a) { sum_z2[a] += r.e(a) * r.e(a) / r.C(a, a); sum_e2[a] += r.e(a) * r.e(a); }
            std::printf("  seed %2u: births %d updates %d unconverged %d first-capped %d  NEES %.3f  err (w,h,H) %+.4f %+.4f %+.4f%s%s\n", seed, r.births, r.updates,
                        r.unconverged, int(r.first_capped), nees, r.e(0), r.e(1), r.e(2), r.note.empty() ? "" : "  REPORTED: ", r.note.c_str());
        }
        bool pass = n_fail == 0;
        std::printf("seeds: %d run, %d with a belief, %d failed (births / state)\n", kSeeds, n_state, n_fail);
        std::printf("births total %d (%d seeds), updates %d, unconverged %d, first update capped in %d seeds\n", tot_births, kSeeds, tot_up, tot_unconv, any_first_capped);
        std::printf("looks before the birth: %.1f on average (the class asks for %.0f)\n", double(sum_born) / kSeeds, double(P.birth_frames));   // REPORTED: late = something argues against the birth
        std::printf("looks used %d of %d\n", tot_up, kSeeds * 72);   // 12-28: a card can pass while the engine refuses the object's later looks (mirror)
        if (n_state > 0)
        {
            const int N = n_state;   // the ANEES is over the seeds that have a belief
            const double lo3 = chi2_quantile(3 * N, 0.025), hi3 = chi2_quantile(3 * N, 0.975), lo1 = chi2_quantile(N, 0.025), hi1 = chi2_quantile(N, 0.975);
            std::printf("ANEES overall %.3f (sum %.2f, chi2(%d) 95%% [%.2f, %.2f] -> ANEES band [%.3f, %.3f])\n", sum_nees / N, sum_nees, 3 * N, lo3, hi3, lo3 / N, hi3 / N);
            if (not (sum_nees >= lo3 and sum_nees <= hi3)) std::printf("  overall ANEES OUTSIDE the band\n");
            const char* nm[3] = {"w", "h", "H"};
            for (int a = 0; a < 3; ++a)
            {
                const bool in = sum_z2[a] >= lo1 and sum_z2[a] <= hi1;
                std::printf("ANEES %s %.3f (sum %.2f, chi2(%d) 95%% [%.2f, %.2f] -> [%.3f, %.3f]) %s\n", nm[a], sum_z2[a] / N, sum_z2[a], N, lo1, hi1, lo1 / N, hi1 / N,
                            in ? "inside" : "OUTSIDE");
            }
            const double prior_err[3] = {std::abs(offset_sd * bp.prior_footprint_std), std::abs(offset_sd * dstd), std::abs(offset_sd * bp.prior_height_std)};
            for (int a = 0; a < 3; ++a)
            {
                const double rms = std::sqrt(sum_e2[a] / N);
                const bool closer = rms < prior_err[a];
                std::printf("size %s: rms error %.4f m, the prior's %.4f m: %s\n", nm[a], rms, prior_err[a], closer ? "closer" : "NOT CLOSER");
                pass = pass and closer;
            }
            if (hangs and esd > 0.0f)
            {
                const double rms = std::sqrt(own_e2 / N), was = std::abs(offset_sd * esd);
                std::printf("own height: mean error %+.4f m, rms %.4f m, the prior's %.4f m: %s; ANEES %.3f [%.3f, %.3f]\n", own_sum / N, rms, was, rms < was ? "closer" : "NOT CLOSER",
                            own_z2 / N, lo1 / N, hi1 / N);
                pass = pass and rms < was;
            }
            if (tot_unconv > 0) std::printf("REPORTED: %d of %d updates hit the solver's 25-step cap (their views are not counted as evidence)\n", tot_unconv, tot_up);
            std::printf("worst error ratio %.2f\n", std::sqrt(*std::max_element(sum_z2, sum_z2 + 3) / N));
        }
        else pass = false;
        if (not pass) return fail("a gate failed: " + std::to_string(n_fail) + " seed(s) failed, or a size no closer than the prior (see above)");
    }
    catch (const std::exception& ex) { return fail(ex.what()); }
    std::printf("staged_class_fit_test OK\n");
    return 0;
}
