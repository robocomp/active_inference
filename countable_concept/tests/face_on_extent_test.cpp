// face_on_extent_test <manifest.concept.toml> [--registration full|half|random] — UB1 (owner-approved 12-09): a face-on view is NOT
// information about the extent along the line of sight.
//
// The defect it pins (potted-plant diagnosis, 12-09): the persistent camera channel re-entered the class footprint prior on EVERY
// frame as depth_unobs_precision·(1 − two_sided) toward the class mean. A face-on view has two_sided = 0 along the line of sight, so
// that extent was dragged to the class mean in one update and reported with a small σ (the boost is added as information). The
// class prior enters ONCE, through Σ₀ at birth; what a view does not span is carried by the likelihood (the camera-visibility
// point model, the free-space rays), not by a re-counted prior.
//
// Truth is NOT the prior and NOT square: w = μ_w + 1.5 sd, h = μ_h − 1.0 sd, H = μ_H + 1.5 sd (a w↔h swap and a pull toward the
// class mean both show in the error). The shape is the manifest's own [[shape.part]] table on that box, yaw 0, back = +y.
// The belief is built by the AGENT's OWN builder, rc::countable_belief_params (countable_belief_params.h): a hand-copied builder
// left symmetric / depth_unobs_precision / clutter_scale_m / camera_visibility / gn_iters at struct defaults (DIAG-wh.md §3).
// Registrations (72 looks, 1 s apart, the camera orbiting at 2.5 m, 1.0 m up, always facing the object):
//   full   — a lap that ENDS exactly face-on to the front (−y);
//   half   — a 180° arc on the front side that ENDS exactly face-on to the +x side (the back never seen);
//   random — a lap whose END angle is drawn per seed (uniform on the circle).
// Each view: the surface points (3 cm grid) the camera's first hit reaches and that fall inside the image, + N(0, sigma_base) noise,
// with the shared camera error (AR(1) in the per-update ρ_cam, staged as the fitter does) and a persistent pose error.
// GATES (per registration, all must hold):
//   (1) ANEES of (w, h, H): the sum of per-seed NEES inside the two-sided 95 % χ²(3N) band and each dimension's Σ z² inside χ²(N)'s,
//       N = the seeds run. The band is computed from dof and N (a COVERAGE choice, 5 % false alarm per quantity), not fitted.
//   (2) on every FACE-ON update the extent along the line of sight moves by no more than its own PRIOR σ (the class prior's sd of
//       that dimension: the yardstick is the prior, not a measured value). Face-on is geometric, from the truth box: the camera lies
//       inside the slab of the OTHER axis, so no face of that other pair is visible and the view sees one face of this pair only.
//   (3) no capped update (the damped GN's step budget).
//   (4) exactly one birth.
// --gates face-on: only (2) and (4) decide the exit code (everything is still printed) — the UB1 regression gate.
// STATUS (12-09, task-UB1-report.md), class fixtures/ub1_box, 20 seeds, full / half / random. The frames carry the camera origin as
// the fitter stages it (has_rays), so the camera-visibility likelihood (EC1) RUNS — the first version of this test staged no rays,
// so "camera_visibility = 1" never reached the engine and its numbers were the visibility-OFF path's.
//   boost on every frame (b6984b48):            ANEES 187 / 417 / 192, capped 905 / 883 / 1025, face-on moves > prior sd 0 / 0 / 0.
//   owner ruling (boost off while EC1 runs):    ANEES 6.3 / 27 / 30,   capped 839 / 704 /  857, face-on moves > prior sd 2 / 2 / 7
//                                               (up to 16 prior sd), extra births (21 / 21 / 23 of 20), extents running to 2.5-4.8 m.
//   So with the visibility likelihood as it is, BOTH arms fail the full gate set: the soft silhouette has no NEGATIVE evidence beside
//   the mask (EC1 concern 1), an over-wide box costs nothing, and without the boost nothing holds the unseen extent. Owner ruling
//   (12-09, second): the boost STAYS (the engine is 3e87177c's) until NE1. Then --gates face-on PASSES and the full gate set is the
//   recorded KNOWN FAILURE (face_on_extent_test_known_failing).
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
#include "countable_belief.h"
#include "countable_config.h"
#include "countable_belief_params.h"
#include "countable_latent_inputs.h"
#include "countable_tracker_cycle.h"
#include "ai_belief/parts_geometry.h"
#include <genericworker.h>
#include "beam_fixture.h"
#include "../../common/capture_clock/mask_detection_table.h"
#include <fstream>
#include <iterator>

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
using namespace rc;
namespace fs = std::filesystem;
namespace trk = rc::countable::trk;
namespace ts = rc::test;

static std::string fmt_state(const CountableBeliefState& q)
{
    char b[160];
    std::snprintf(b, sizeof b, "(%.3f %.3f %.3f %.3f %.3f %.3f)", q.cx, q.cy, q.H, q.w, q.h, q.yaw);
    return b;
}
static int fail(const std::string& why) { std::printf("face_on_extent_test FAILED: %s\n", why.c_str()); return 1; }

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
    p.band_z0 = 0.0f; p.band_z1 = c.tracker_birth_height_m;   // floor-anchored classes only (birth_band() of the agent for the rest)
    p.frag_enabled = c.birth_frag_enabled; p.frag_cell_m = c.birth_frag_cell_m; p.frag_max_pts = c.birth_frag_max_pts; p.frag_delta_ms = c.birth_frag_delta_ms;
    p.admit_plausibility = c.birth_admit_plausibility;
    p.prior_footprint_m = c.ai2_prior_footprint_m; p.prior_depth_m = c.ai2_prior_depth_m;
    p.recall_pi_move = c.recall_pi_move; p.recall_log_prior_new = c.recall_log_prior_new;
    p.merge_overlap = c.tracker_merge_overlap;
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
};

// Seeds: a COMPUTE CHOICE (20 independent noise draws, ~0.1-0.5 s each), not a model number. The gate is the AVERAGE NEES over them: the sum of N
// per-seed NEES is chi2(3N) when the engine is calibrated (per dim chi2(N)), a far sharper test than one draw, whose chi2(3) band accepts a
// covariance 4x too small or 10x too large.
constexpr int kSeeds = 20;

struct Res
{
    Eigen::Vector3d e = Eigen::Vector3d::Zero(); Eigen::Matrix3d C = Eigen::Matrix3d::Identity();
    int births = 0, updates = 0, unconverged = 0, points = 0; bool first_capped = false; std::string fail_msg;
    int face_on = 0, face_on_bad = 0; float face_on_max_move = 0.0f; std::string face_on_msg;   // gate (2)
    std::string note;   // a gate that is printed but not deciding (--gates face-on)
};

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
    if (argc < 2) return fail("usage: face_on_extent_test <path-to-<class>.concept.toml> [--registration full|half|random]");
    const fs::path path = fs::absolute(argv[1]);
    enum class Reg { full, half, random };
    std::vector<Reg> regs{Reg::full, Reg::half, Reg::random};   // default: all three
    // --gates face-on: ONLY gates (2) and (4) decide the exit code (the rest is still printed). The UB1 regression gate: it is what the
    // per-frame footprint boost broke, and it is free of the separate calibration item that keeps (1) and (3) open (task-UB1-report.md).
    bool face_on_only = false, generic_pmb = false;   // --generic-pmb: the PMB-birth arm of the loader on a class with NO table rows
    for (int i = 2; i < argc; ++i) if (std::string_view(argv[i]) == "--generic-pmb") generic_pmb = true;
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string_view(argv[i]) == "--gates")
        {
            if (std::string_view(argv[i + 1]) != "face-on") return fail("--gates takes only face-on");
            face_on_only = true;
        }
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string_view(argv[i]) == "--registration")
        {
            const std::string_view a = argv[i + 1];
            if (a == "full") regs = {Reg::full};
            else if (a == "half") regs = {Reg::half};
            else if (a == "random") regs = {Reg::random};
            else return fail("--registration must be full, half or random");
        }
    const std::string cls = path.filename().string().substr(0, path.filename().string().find('.'));
    try
    {
        // ── the class config, loaded by the agent's own loader from a sandbox with the agent's relative layout ──
        const fs::path repo = fs::path(REPO_DIR), staged = path.parent_path();
        fs::path cfgfile = staged / "etc" / "config.toml";
        const fs::path box = fs::temp_directory_path() / ("face_on_extent_" + cls + "_" + std::to_string(::getpid()));
        const fs::path agent = box / (cls + "_concept");
        fs::remove_all(box);
        fs::create_directories(agent / "etc");
        fs::create_directories(box / "common" / "concept_manifest");
        if (not fs::exists(cfgfile)) cfgfile = repo / (cls + "_concept") / "etc" / "config.toml";   // the hand-made class's own config
        if (not fs::exists(cfgfile)) return fail("no etc/config.toml for " + cls);
        fs::copy_file(path, box / "common" / "concept_manifest" / (cls + ".concept.toml"));
        for (const char* shared : {"mask_acf_by_time.csv", "lidar_acf_by_time.csv", "rgb_acf_by_time.csv"})
            fs::copy_file(repo / "common" / "concept_manifest" / shared, box / "common" / "concept_manifest" / shared);
        // The merge needs the class's detection table. The shared measured CSV, unless the staged class DECLARES ITS OWN (a fixture class
        // no detector was ever run on: its own file, labelled synthetic). The agent's loader reads it from the same relative place.
        fs::copy_file(fs::exists(staged / "mask_pd_by_visibility.csv") and not generic_pmb ? staged / "mask_pd_by_visibility.csv"
                                                                      : repo / "common" / "concept_manifest" / "mask_pd_by_visibility.csv",
                      box / "common" / "concept_manifest" / "mask_pd_by_visibility.csv");
        fs::copy_file(cfgfile, agent / "etc" / "config.toml");
        if (generic_pmb)
        {   // the shared table has no rows for this class: PMB birth must start on the generic prior, not refuse
            std::ifstream in(agent / "etc" / "config.toml");
            std::string txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            in.close();
            const auto k = txt.find("\nBirthModel = \"base\"");   // at a line start: the comment above quotes it
            if (k == std::string::npos) return fail("--generic-pmb: no BirthModel = \"base\" in the config");
            txt.replace(k + 1, std::string("BirthModel = \"base\"").size(), "BirthModel = \"pmb\"");
            std::ofstream out(agent / "etc" / "config.toml"); out << txt;
        }
        fs::current_path(agent);
        ConfigLoader cl;
        cl.load("etc/config.toml");
        const rc::CountableConfig cfg = rc::load_countable_config(cl);   // throws if the PMB arm refuses
        if (generic_pmb)
        {
            bool generic = false;
            const auto t = rc::capture::detection_table_or_generic(cfg.mask_pd_table_path, cfg.concept_class, &generic);
            const bool ok = cfg.birth_model == "pmb" and t and generic and t->clutter_rate == 0.5f and t->pd.size() == 1 and t->pd[0] == 0.5f
                            and cfg.merge_clutter_rate == 0.5f;
            std::printf("generic-pmb: class %s birth_model=%s generic=%d clutter=%.2f -> %s\n", cls.c_str(), cfg.birth_model.c_str(),
                        int(generic), t ? t->clutter_rate : -1.0f, ok ? "PASS" : "FAIL");
            fs::current_path(box.parent_path());
            fs::remove_all(box);
            return ok ? 0 : 1;
        }
        fs::current_path(box);
        fs::remove_all(box);

        // the AGENT's builder; the frames stage no wall, so no room geometry is pushed to the belief (the wall explain-away stays off)
        const CountableBeliefParams bp = rc::countable_belief_params(cfg, /*have_room_geometry*/ false, ts::test_beam_config());
        // The tracker's birth band below assumes z0 = 0 (floor-anchored); refuse anything else rather than mis-birth it.
        if (bp.vertical_extent_m > 0.0f) return fail("class is not floor-anchored (vertical_extent_m " + std::to_string(bp.vertical_extent_m) + "): this gate's birth band assumes z0 = 0");
        const trk::CoreParams P = core_params(cfg, bp);
        const float dstd = bp.prior_depth_std > 0.0f ? bp.prior_depth_std : bp.prior_footprint_std;
        const float dmean = bp.prior_depth_m > 0.0f ? bp.prior_depth_m : bp.prior_footprint_m;
        // the truth: NOT the prior and NOT square (w = μ + 1.5 sd, h = μ − 1.0 sd, H = μ + 1.5 sd)
        const float tw = bp.prior_footprint_m + 1.5f * bp.prior_footprint_std, th = dmean - 1.0f * dstd,
                    tH = bp.prior_height_m + 1.5f * bp.prior_height_std;
        std::printf("class %s  persistent=%d symmetric=%d camera_visibility=%d depth_unobs_precision=%.0f  parts=%zu  prior w %.3f±%.3f h %.3f±%.3f H %.3f±%.3f  truth w %.3f h %.3f H %.3f\n",
                    cls.c_str(), int(bp.persistent), int(bp.symmetric), int(bp.camera_visibility), bp.depth_unobs_precision, bp.shape_parts.size(),
                    bp.prior_footprint_m, bp.prior_footprint_std, dmean, dstd, bp.prior_height_m, bp.prior_height_std, tw, th, tH);
        if (not bp.persistent) return fail("the class is not on the persistent path (Model.LidarMeasuresOnGated): this test is about that path");

        // ── the truth: the class's parts on the (tw, th, tH) box at (cx, cy), yaw 0 ──
        const float cx = 0.4f, cy = -0.3f;
        rc::ai::parts::Table T;
        T.parts = bp.shape_parts; T.solid_is_parts = bp.solid_parts;
        std::vector<ts::SceneBox> truth;
        for (const auto& q : rc::ai::parts::carve_parts(tw, th, tH, T, 0.0f))
            truth.push_back({Eigen::Vector2f(cx + q.cx, cy + q.cy), 0.0f, q.sx, q.sy, q.z1, q.z0});

        int all_ok = 0;
        for (const Reg reg : regs)
        {
        const char* reg_name = reg == Reg::full ? "full orbit, ends face-on to the front (-y)"
                             : reg == Reg::half ? "half-arc on the front side, ends face-on to the +x side"
                                                : "full orbit, END angle drawn per seed";
        const auto run_seed = [&](unsigned seed, Res& r) -> bool
        {
        const auto bad = [&r](const std::string& w) { r.fail_msg = w; return false; };   // recorded, printed per seed: the run goes on to the other seeds
        // ── views ──
        constexpr int kViews = 72;                 // >= 30
        constexpr float kPi = 3.14159265f;
        // full: a lap, 5 deg apart, the LAST look exactly face-on to the front (-y). half: a 180 deg arc on the FRONT side (y < cy), the way
        // the robot sees the object from where it drives (the back, +y, never in view), the LAST look exactly face-on to the +x side.
        // random: a lap whose last look is at an angle drawn per seed (its own generator, so the noise draws are the full lap's).
        std::mt19937 gend(7000u + seed);
        const float a_end = reg == Reg::full ? -0.5f * kPi : reg == Reg::half ? 0.0f
                          : std::uniform_real_distribution<float>(-kPi, kPi)(gend);
        const auto ang = [&](int k)
        {
            return reg == Reg::half ? -kPi + kPi * float(k + 1) / float(kViews)
                                    : a_end - 2.0f * kPi * float(kViews - 1 - k) / float(kViews);
        };
        constexpr float kCamZ = 1.0f, kOrbit = 2.5f, kGrid = 0.03f;   // camera height / orbit radius: a hand-held ZED-like mount (a choice)
        std::mt19937 gen(1000u + seed);            // the noise seed: reproducible per seed
        std::normal_distribution<float> noise(0.0f, bp.sigma_base_m), unit(0.0f, 1.0f);
        const auto view_of = [&](int k) -> trk::SliceIn
        {
            const float a = ang(k);
            ts::Camera cam;
            cam.pos = Eigen::Vector3f(cx + kOrbit * std::cos(a), cy + kOrbit * std::sin(a), kCamZ);
            cam.heading = std::atan2(cy - cam.pos.y(), cx - cam.pos.x());
            trk::SliceIn s;
            s.index = 0; s.label = cfg.concept_class; s.confidence = 0.9f; s.support_ok = true; s.may_fit = true; s.frame_weight = 1.0f;
            const auto add = [&](const Eigen::Vector3f& p)
            {
                const Eigen::Vector3f d = p - cam.pos; const float dist = d.norm();
                const float hit = ts::first_hit(cam.pos, d / dist, truth, {}, false);
                if (hit < dist - 5e-3f) return;                // something (the object itself) is in front of it
                if (not cam.project(p)) return;                // outside the image
                s.points.push_back(p + Eigen::Vector3f(noise(gen), noise(gen), noise(gen)));
            };
            for (const auto& b : truth)
            {
                const int nx = std::max(2, int(b.w / kGrid)), ny = std::max(2, int(b.h / kGrid)), nz = std::max(2, int((b.H - b.z0) / kGrid));
                const auto fx = [&](int i) { return b.c.x() - 0.5f * b.w + b.w * (float(i) + 0.5f) / float(nx); };
                const auto fy = [&](int j) { return b.c.y() - 0.5f * b.h + b.h * (float(j) + 0.5f) / float(ny); };
                const auto fz = [&](int l) { return b.z0 + (b.H - b.z0) * (float(l) + 0.5f) / float(nz); };
                for (int i = 0; i < nx; ++i) for (int l = 0; l < nz; ++l) for (const float sy : {-1.0f, 1.0f}) add({fx(i), b.c.y() + sy * (0.5f * b.h + 2e-3f), fz(l)});
                for (int j = 0; j < ny; ++j) for (int l = 0; l < nz; ++l) for (const float sx : {-1.0f, 1.0f}) add({b.c.x() + sx * (0.5f * b.w + 2e-3f), fy(j), fz(l)});
                for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) add({fx(i), fy(j), b.H + 2e-3f});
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
            // the camera origin of the rays, as the fitter stages it (countable_fitter.cpp: frame.cam_origin / has_rays): without it the
            // camera-visibility likelihood never runs (CountableBelief::update sets view_origin_ only on a frame with rays)
            if (bp.footprint_residual or bp.camera_visibility) { f.cam_origin = Eigen::Vector3f(robot.x(), robot.y(), kCamZ); f.has_rays = true; }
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
            std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>& last, float area)
            { return trk::merge_sweep(insts, last, area, P, [&](std::uint64_t, std::uint64_t drop, float) { insts.erase(drop); }); }
            std::vector<TrackView> tracks()
            { std::vector<TrackView> t; for (auto& [id, inst] : insts) { t.push_back(trk::track_view(id, inst, false)); inst.assigned_mask_idxs.clear(); } return t; }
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
        rc::ai::view::ViewState vstate;
        std::optional<Eigen::Vector2f> prev_cam;
        const Eigen::Vector3f epose(std::sqrt(float(sigma_pose(0, 0))) * unit(gen), std::sqrt(float(sigma_pose(1, 1))) * unit(gen),
                                    std::sqrt(float(sigma_pose(2, 2))) * unit(gen));
        for (int k = 0; k < kViews; ++k)
        {
            trk::CycleIn in;
            in.cycle = k + 1; in.pkt_valid = true; in.room_id = 1; in.has_polygon = true;
            in.polygon = {{-6, -6}, {6, -6}, {6, 6}, {-6, 6}};
            in.frame_id = k + 1; in.stamp_ms = 1'000'000 + 1000ull * std::uint64_t(k); in.new_observation = true;
            trk::SliceIn s = view_of(k);
            const float a = ang(k);
            const Eigen::Vector3f robot(cx + kOrbit * std::cos(a), cy + kOrbit * std::sin(a), 0.0f);
            if (s.points.empty()) return bad("view " + std::to_string(k) + " sees no point of the object");
            last_view_points = int(s.points.size());
            in.slices.push_back(s);
            scene.observe_wall(in.stamp_ms);
            trk::CycleEv rec = trk::run_cycle(st, std::move(in), P, scene, hooks, true);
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
                    b_init = true;
                    // the points as seen with that camera error (an offset, scale and yaw of the object, theta = [cx, cy, H, w, h, yaw]) and the persistent pose error e
                    // (a rotation about the robot and a shift, the lever of the pose chain)
                    std::vector<Eigen::Vector3f> seen;
                    seen.reserve(sl->points.size());
                    const float cb = std::cos(bcam(5)), sb = std::sin(bcam(5)), ce = std::cos(epose(2)), se = std::sin(epose(2));
                    for (const auto& q : sl->points)
                    {
                        const float dx = (q.x() - cx) * (1.0f + bcam(3) / tw), dy = (q.y() - cy) * (1.0f + bcam(4) / th);
                        Eigen::Vector3f v(cx + bcam(0) + cb * dx - sb * dy, cy + bcam(1) + sb * dx + cb * dy, q.z() * (1.0f + bcam(2) / tH));
                        const float rx = v.x() - cam_xy.x(), ry = v.y() - cam_xy.y();
                        v.x() = cam_xy.x() + ce * rx - se * ry + epose(0); v.y() = cam_xy.y() + se * rx + ce * ry + epose(1);
                        seen.push_back(v);
                    }
                    // GATE (2): face-on ⇔ the camera lies inside the truth's slab of the OTHER axis (no face of that pair is visible), so the
                    // view sees one face of the pair along the line of sight; the extent along it must move by no more than its PRIOR σ.
                    const bool on_x = std::abs(cam_xy.y() - cy) < 0.5f * th, on_y = std::abs(cam_xy.x() - cx) < 0.5f * tw;
                    const auto los_extent = [&](const CountableBeliefState& q, bool along_x, float& prior_sd) -> float
                    {   // the estimate's local axis that lies along world x (or y); w is local x
                        const bool w_along_x = std::abs(std::cos(q.yaw)) >= std::abs(std::sin(q.yaw));
                        const bool use_w = w_along_x == along_x;
                        prior_sd = use_w ? bp.prior_footprint_std : dstd;
                        return use_w ? q.w : q.h;
                    };
                    const CountableBeliefState before = inst.ai2_belief.state();
                    (void) inst.ai2_belief.update(frame_of(seen, robot, rho, staged, dr));
                    for (const bool along_x : {true, false})
                    {
                        if (not (along_x ? on_x : on_y)) continue;
                        float sd0 = 0.0f, sd1 = 0.0f;
                        const float e0 = los_extent(before, along_x, sd0), e1 = los_extent(inst.ai2_belief.state(), along_x, sd1);
                        const float mv = std::abs(e1 - e0), lim = std::min(sd0, sd1);   // a swap of labels mid-update moves the yardstick too
                        ++r.face_on;
                        r.face_on_max_move = std::max(r.face_on_max_move, mv / lim);
                        if (mv > lim)
                        {
                            ++r.face_on_bad;
                            if (r.face_on_msg.empty())
                                r.face_on_msg = "update " + std::to_string(updates) + " (view " + std::to_string(k) + "): the line-of-sight extent moved " +
                                                std::to_string(e0) + " -> " + std::to_string(e1) + " (> its prior sd " + std::to_string(lim) + "); state (cx cy H w h yaw) " +
                                                fmt_state(before) + " -> " + fmt_state(inst.ai2_belief.state()) + ", " + std::to_string(seen.size()) + " points";
                        }
                    }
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
        // EVERY update must converge (review 4): a capped update could drop prior information that later converged updates then mask
        // not a return: the seed still has a state, so its NEES is reported next to the failure (the whole picture, owner ruling 12-08)
        if (bp.persistent and unconverged > 0) (face_on_only ? r.note : r.fail_msg) = std::to_string(unconverged) + " of " + std::to_string(updates) + " updates did not converge (25-step cap); first update capped: " + (first_capped ? "yes" : "no");

        const auto& s = inst.ai2_belief.state(); const auto& S = inst.ai2_belief.covariance();
        // a c2v class's yaw modes are one body (yaw ≡ yaw + 90°): the estimate's extent along the truth's x is h when its local x lies
        // along world y. A label choice of the symmetry, not a tolerance; an asymmetric class is scored as labelled.
        const bool swap = bp.symmetric and std::abs(std::sin(s.yaw)) > std::abs(std::cos(s.yaw));
        const int idx[3] = {swap ? 4 : 3, swap ? 3 : 4, 2};
        const double est[3] = {swap ? s.h : s.w, swap ? s.w : s.h, s.H}, tru[3] = {tw, th, tH};
        for (int a = 0; a < 3; ++a)
        {
            r.e(a) = est[a] - tru[a];
            for (int b = 0; b < 3; ++b) r.C(a, b) = S(idx[a], idx[b]);
        }
        return true;
        };

        std::printf("\n== %s: %d seeds, %d views each\n", reg_name, kSeeds, 72);
        double sum_nees = 0.0, sum_z2[3] = {0, 0, 0};
        int tot_births = 0, tot_up = 0, any_first_capped = 0, tot_unconv = 0, n_state = 0, n_fail = 0, n_nostate = 0, tot_face_on = 0, tot_face_on_bad = 0;
        float worst_face_on = 0.0f;
        for (unsigned seed = 0; seed < unsigned(kSeeds); ++seed)
        {
            Res r;
            const bool has_state = run_seed(seed, r);   // false: no usable belief (births != 1, never updated, ...)
            tot_births += r.births; tot_up += r.updates; tot_unconv += r.unconverged; any_first_capped += r.first_capped;
            tot_face_on += r.face_on; tot_face_on_bad += r.face_on_bad; worst_face_on = std::max(worst_face_on, r.face_on_max_move);
            if (not r.face_on_msg.empty()) r.fail_msg += (r.fail_msg.empty() ? "" : "; ") + std::to_string(r.face_on_bad) + " face-on update(s) moved the unseen extent, first: " + r.face_on_msg;
            if (not r.fail_msg.empty()) ++n_fail;
            if (not has_state) { ++n_nostate; std::printf("  seed %2u: FAILED, no belief: %s\n", seed, r.fail_msg.c_str()); continue; }
            const double nees = r.e.dot(r.C.ldlt().solve(r.e));
            if (not std::isfinite(nees)) { ++n_nostate; ++n_fail; std::printf("  seed %2u: FAILED, non-finite covariance\n", seed); continue; }
            ++n_state; sum_nees += nees;
            for (int a = 0; a < 3; ++a) sum_z2[a] += r.e(a) * r.e(a) / r.C(a, a);
            std::printf("  seed %2u: births %d updates %d unconverged %d first-capped %d  NEES %.3f  err (w,h,H) %+.4f %+.4f %+.4f%s%s\n", seed, r.births, r.updates,
                        r.unconverged, int(r.first_capped), nees, r.e(0), r.e(1), r.e(2), r.fail_msg.empty() ? "" : "  FAILED: ", r.fail_msg.c_str());
            if (not r.note.empty()) std::printf("           (not gated here: %s)\n", r.note.c_str());
        }
        bool pass = n_fail == 0;
        std::printf("seeds: %d run, %d with a belief, %d failed (convergence / births / state)\n", kSeeds, n_state, n_fail);
        std::printf("births total %d (%d seeds), updates %d, unconverged %d, first update capped in %d seeds\n", tot_births, kSeeds, tot_up, tot_unconv, any_first_capped);
        std::printf("face-on updates %d, %d moved the line-of-sight extent by more than its prior sd (worst move %.2f prior sd)\n", tot_face_on, tot_face_on_bad,
                    worst_face_on);
        if (n_state > 0)
        {
            const int N = n_state;   // the ANEES is over the seeds that have a belief
            const double lo3 = chi2_quantile(3 * N, 0.025), hi3 = chi2_quantile(3 * N, 0.975), lo1 = chi2_quantile(N, 0.025), hi1 = chi2_quantile(N, 0.975);
            std::printf("ANEES overall %.3f (sum %.2f, chi2(%d) 95%% [%.2f, %.2f] -> ANEES band [%.3f, %.3f])\n", sum_nees / N, sum_nees, 3 * N, lo3, hi3, lo3 / N, hi3 / N);
            if (not (sum_nees >= lo3 and sum_nees <= hi3)) { std::printf("  overall ANEES OUTSIDE the band\n"); pass = pass and face_on_only; }
            const char* nm[3] = {"w", "h", "H"};
            for (int a = 0; a < 3; ++a)
            {
                const bool in = sum_z2[a] >= lo1 and sum_z2[a] <= hi1;
                std::printf("ANEES %s %.3f (sum %.2f, chi2(%d) 95%% [%.2f, %.2f] -> [%.3f, %.3f]) %s\n", nm[a], sum_z2[a] / N, sum_z2[a], N, lo1, hi1, lo1 / N, hi1 / N,
                            in ? "inside" : "OUTSIDE");
                pass = pass and (in or face_on_only);
            }
        }
        else pass = false;
        std::printf("%s: %s%s\n", reg_name, pass ? "PASS" : "FAIL (a seed failed a gate, or an ANEES outside its chi2 95 % band; see above)",
                    face_on_only ? " [--gates face-on: only gates (2) and (4) decide]" : "");
        all_ok += pass ? 0 : 1;
        }
        if (all_ok) return fail(std::to_string(all_ok) + " registration(s) failed");
    }
    catch (const std::exception& ex) { return fail(ex.what()); }
    std::printf("face_on_extent_test OK\n");
    return 0;
}
