// of1_belief_test — OF1 Task 7: the countable belief reads the BASE of a `rests_on` body (plan 2026-12-09-on-furniture-support.md).
//
// A synthetic cup (the of1_cup TEST class, fixtures/of1_cup, loaded by the agent's own loader and built by the agent's own params
// builder) on a synthetic table, rendered as first-hit camera clouds from a ring of views. Truth is NOT the prior:
//   the table PUBLISHES its top at 0.74 ± 0.03 (the span staged on the cup instance), its TRUE top is 0.77;
//   the cup's own-height prior is 0.10 ± 0.03, its TRUE own height 0.085 (true top H = 0.855); footprint 0.07 × 0.09 against the
//   class's 0.08 × 0.08.
// Checks (stated before the first run; every σ is the belief's own, no bound is fitted):
//   (1) the height prior a rests_on instance enters is N(b̄ + h̄, σ_h² + σ_b²): the class prior's H mean and variance (prior_cov_diag);
//   (2) height_evidence() is nullopt before any frame;
//   (3) after 20 views the H error is within 2σ of the posterior; the base the span carries (what Task 8 publishes) is the staged one,
//       |b̄ − 0.77| within the table's σ_b = 0.03 — the belief is not where the base is estimated (approach (c) is deferred), so this
//       pins only that nothing in the update moved it;
//   (4) height_evidence()'s mean is within 2 of its own σ of the true top 0.855, and its σ is not the prior's (it is data-only);
//   (5) a floor-anchored instance is unchanged: the same frames (a box on the floor) through a floor span and a rests_on span with b = 0,
//       σ_b² = 0 and contact σ 0 give a BIT-identical posterior (state and covariance);
//   (6) the bottom face carries the base's variance: a point under the base has its R raised by (∂sdf/∂b)²·(σ_b² + σ_c²) = σ_b² + σ_c²,
//       a point on a side face (∂sdf/∂b = 0) keeps its R;
//   (7) b > 0 sites in the belief: the SDF and the beam part stand on [b, H], not [0, H];
//   (8) the birth plausibility marginalises the cloud's TOP over the support candidates: one floor candidate of variance 0 reduces to
//       the floor form (birth_height_log_evidence on the same number); the cup's cloud is evidence FOR the class (P above the bare
//       label prior π_cls) over {floor, table, unmodelled}, and AGAINST it on the floor alone (only the outlier fraction ε explains it).
// STATED: apply_constraints floors w, h, H at 0.10 m (a pre-OF1 physical floor), so the cup's 0.07 × 0.09 footprint is reported at
// 0.10 × 0.10; no footprint is scored here.
// Run: LANG=es_ES.UTF-8 ./of1_belief_test
#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>
#include <Eigen/Dense>
#include "countable_belief.h"
#include "countable_config.h"
#include "countable_belief_params.h"
#include "countable_latent_inputs.h"
#include "countable_support_mixture.h"
#include "countable_support_stager.h"
#include "ai_belief/parts_geometry.h"
#include <genericworker.h>
#include "beam_fixture.h"
#include "test_scene.h"

#ifndef REPO_DIR
#error "REPO_DIR must name the repository root"
#endif
namespace fs = std::filesystem;
namespace ts = rc::test;
namespace sup = rc::countable::support;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// The of1_cup class config, loaded by the agent's own loader from a sandbox with the agent's relative layout (face_on_extent_test's).
static rc::CountableConfig cup_config()
{
    const fs::path repo = fs::path(REPO_DIR), fx = repo / "countable_concept" / "tests" / "fixtures" / "of1_cup";
    const fs::path box = fs::temp_directory_path() / ("of1_belief_" + std::to_string(::getpid()));
    const fs::path agent = box / "of1_cup_concept";
    fs::remove_all(box);
    fs::create_directories(agent / "etc");
    fs::create_directories(box / "common" / "concept_manifest");
    fs::copy_file(fx / "of1_cup.concept.toml", box / "common" / "concept_manifest" / "of1_cup.concept.toml");
    for (const char* shared : {"mask_acf_by_time.csv", "lidar_acf_by_time.csv", "rgb_acf_by_time.csv"})
        fs::copy_file(repo / "common" / "concept_manifest" / shared, box / "common" / "concept_manifest" / shared);
    fs::copy_file(fx / "etc" / "config.toml", agent / "etc" / "config.toml");
    const auto cwd = fs::current_path();
    fs::current_path(agent);
    ConfigLoader cl;
    cl.load("etc/config.toml");
    const rc::CountableConfig c = rc::load_countable_config(cl);
    fs::current_path(cwd);
    fs::remove_all(box);
    return c;
}

// The scene: a table (true top 0.77) and the cup on it. Truth ≠ prior everywhere.
constexpr float kTableTop = 0.77f, kCupOwn = 0.085f, kCupTop = kTableTop + kCupOwn;   // 0.855
constexpr float kCupX = 0.15f, kCupY = -0.10f, kCupW = 0.07f, kCupD = 0.09f;

// One first-hit camera view of `target` among `scene`: its faces on a 5 mm grid (2 mm outside the face, as face_on_extent_test), kept
// when the camera's first hit is that point and it falls in the image, each moved along its ray by the ZED depth noise
// σ_d = DepthSigma0M + DepthSigmaRangeCoef·r² (tb1_table_test's model); R = σ_base² + σ_d².
struct View { std::vector<Eigen::Vector3f> pts; std::vector<float> R; Eigen::Vector3f cam; };
static View render(const ts::SceneBox& target, const std::vector<ts::SceneBox>& scene, float angle, const rc::CountableBeliefParams& p,
                   std::mt19937& rng)
{
    constexpr float kRing = 1.0f, kCamUp = 0.30f, kGrid = 0.005f;   // a camera 1 m out, 30 cm above the target's top (a choice)
    std::normal_distribution<float> n01(0.0f, 1.0f);
    View v;
    ts::Camera cam;
    cam.pos = Eigen::Vector3f(target.c.x() + kRing * std::cos(angle), target.c.y() + kRing * std::sin(angle), target.H + kCamUp);
    cam.heading = std::atan2(target.c.y() - cam.pos.y(), target.c.x() - cam.pos.x());
    v.cam = cam.pos;
    const auto add = [&](const Eigen::Vector3f& q)
    {
        const Eigen::Vector3f d = q - cam.pos; const float dist = d.norm();
        if (ts::first_hit(cam.pos, d / dist, scene, {}, false) < dist - 5e-3f) return;
        if (not cam.project(q)) return;
        const float sd = p.depth_sigma0_m + p.depth_sigma_range_coef * dist * dist;
        v.pts.push_back(q + (sd * n01(rng)) * (d / dist));
        v.R.push_back(p.sigma_base_m * p.sigma_base_m + sd * sd);
    };
    const auto& b = target;
    const int nx = std::max(2, int(b.w / kGrid)), ny = std::max(2, int(b.h / kGrid)), nz = std::max(2, int((b.H - b.z0) / kGrid));
    const auto fx = [&](int i) { return b.c.x() - 0.5f * b.w + b.w * (float(i) + 0.5f) / float(nx); };
    const auto fy = [&](int j) { return b.c.y() - 0.5f * b.h + b.h * (float(j) + 0.5f) / float(ny); };
    const auto fz = [&](int l) { return b.z0 + (b.H - b.z0) * (float(l) + 0.5f) / float(nz); };
    for (int i = 0; i < nx; ++i) for (int l = 0; l < nz; ++l) for (const float sy : {-1.0f, 1.0f}) add({fx(i), b.c.y() + sy * (0.5f * b.h + 2e-3f), fz(l)});
    for (int j = 0; j < ny; ++j) for (int l = 0; l < nz; ++l) for (const float sx : {-1.0f, 1.0f}) add({b.c.x() + sx * (0.5f * b.w + 2e-3f), fy(j), fz(l)});
    for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j) add({fx(i), fy(j), b.H + 2e-3f});
    return v;
}

// The persistent-path frame as face_on_extent_test stages it (the fitter's stage_persistent inputs, the views at rest).
static rc::CountableFrame frame_of(const View& v, const rc::CountableBeliefParams& p)
{
    const rc::LatentInputs li = rc::persistent_latent_inputs({p.common_mode_pos_std, p.common_mode_size_std, p.common_mode_yaw_std}, rc::LatentView{});
    rc::CountableFrame f;
    f.points = v.pts;
    f.R = v.R;
    std::vector<float> zs; for (const auto& q : f.points) zs.push_back(q.z());
    std::ranges::sort(zs);
    f.z_top_obs = zs.empty() ? 0.0f : zs[std::min(zs.size() - 1, std::size_t(0.97 * double(zs.size())))];   // the robust (p97) top
    f.sig2_cam = li.sig2_cam; f.sig2_L = li.sig2_L; f.fresh_cam = li.fresh; f.fresh_cam_xy = li.fresh_xy; f.run_cam = li.run_cam;
    f.fresh_L = li.fresh;
    f.sigma_pose = Eigen::Matrix3d(Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal());
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = v.cam.head<2>(); f.camera_xy = f.robot_xy;
    f.mask_error_rate = 0.085;
    if (p.footprint_residual or p.camera_visibility) { f.cam_origin = v.cam; f.has_rays = true; }
    return f;
}

// 20 views on a 120° arc on the camera's side, the same draws for every params set handed in (seeded).
static std::vector<View> views_of(const ts::SceneBox& cup, const std::vector<ts::SceneBox>& scene, const rc::CountableBeliefParams& p)
{
    std::mt19937 rng(20261209u);
    std::vector<View> out;
    for (int k = 0; k < 20; ++k)
        out.push_back(render(cup, scene, float(-150.0 + 120.0 * k / 19.0) * 0.017453293f, p, rng));
    return out;
}

static rc::CountableBeliefState seed_of(const View& v, const rc::CountableBeliefParams& p)
{
    Eigen::Vector3f m = Eigen::Vector3f::Zero();
    std::vector<float> zs;
    for (const auto& q : v.pts) { m += q; zs.push_back(q.z()); }
    m /= float(v.pts.size());
    std::ranges::sort(zs);
    return {m.x(), m.y(), zs[std::size_t(0.97 * double(zs.size() - 1))], p.prior_footprint_m, p.depth_mean(), 0.0f};
}

int main()
{
    std::setlocale(LC_ALL, "");   // the agents run under LANG=es_ES.UTF-8 (decimal comma); the manifest and config parse must not care
    const rc::CountableConfig cfg = cup_config();
    CHECK(cfg.support_block.has_value());
    const rc::CountableBeliefParams base_p = rc::countable_belief_params(cfg, /*have_room_geometry*/ false, ts::test_beam_config());
    CHECK(base_p.persistent);
    CHECK(base_p.span().rests_on());
    CHECK(base_p.support_contact_sigma_m == cfg.support_contact_sigma_m);
    const float h_own = cfg.support_block->own_height_mean_m, sd_own = cfg.support_block->own_height_sd_m;
    std::printf("of1_cup: own height %.3f ± %.3f, sigma_base %.3f, contact %.4f, persistent %d\n", h_own, sd_own, base_p.sigma_base_m,
                base_p.support_contact_sigma_m, int(base_p.persistent));

    // ── the cup on the table, the span staged at the table's published top ──
    constexpr float kPubTop = 0.74f, kPubSd = 0.03f;
    rc::CountableBeliefParams p = base_p;
    p.set_span({p.vertical_extent_m, true, kPubTop, kPubSd * kPubSd});

    // (1) the height prior
    {
        const rc::CountableBelief b0(rc::CountableBeliefState{kCupX, kCupY, 0.9f, 0.08f, 0.08f, 0.0f}, p);
        const auto P0 = b0.prior_cov_diag();
        std::printf("(1) height prior: mean %.4f (want %.4f)  var %.6f (want %.6f)\n", p.height_prior_mean(), kPubTop + h_own, P0(2),
                    sd_own * sd_own + kPubSd * kPubSd);
        CHECK(std::abs(p.height_prior_mean() - (kPubTop + h_own)) < 1e-6f);
        CHECK(std::abs(P0(2) - (sd_own * sd_own + kPubSd * kPubSd)) < 1e-9f);
        CHECK(std::abs(p.height_prior_var() - P0(2)) < 1e-9f);
    }

    const ts::SceneBox table{Eigen::Vector2f(0.0f, 0.0f), 0.0f, 1.20f, 0.80f, kTableTop, 0.0f};
    const ts::SceneBox cup{Eigen::Vector2f(kCupX, kCupY), 0.0f, kCupW, kCupD, kCupTop, kTableTop};
    const std::vector<View> views = views_of(cup, {table, cup}, p);
    for (const auto& v : views) CHECK(v.pts.size() >= 20);
    if (bad) { std::printf("of1_belief_test: no cloud rendered\n"); return 1; }

    rc::CountableBelief b(seed_of(views[0], p), p);
    CHECK(not b.height_evidence().has_value());                                         // (2)
    for (const auto& v : views) b.update(frame_of(v, p));
    const auto& s = b.state();
    const double sH = std::sqrt(double(b.covariance()(2, 2)));
    std::printf("(3) H %.4f ± %.4f (truth %.4f, err %+.4f = %+.2f sd)  w %.3f h %.3f  base %.3f ± %.3f\n", s.H, sH, kCupTop, s.H - kCupTop,
                (s.H - kCupTop) / sH, s.w, s.h, b.params().support_base_m, std::sqrt(b.params().support_base_var));
    CHECK(std::abs(double(s.H) - double(kCupTop)) <= 2.0 * sH);
    CHECK(b.params().support_base_m == kPubTop and b.params().support_base_var == kPubSd * kPubSd);
    CHECK(std::abs(double(b.params().support_base_m) - double(kTableTop)) <= double(kPubSd));
    const auto ev = b.height_evidence();                                                 // (4)
    CHECK(ev.has_value());
    if (ev)
    {
        const double sev = std::sqrt(double(ev->second));
        std::printf("(4) height_evidence %.4f ± %.4f (truth %.4f, %+.2f sd); prior sd %.4f\n", ev->first, sev, kCupTop,
                    (ev->first - kCupTop) / sev, std::sqrt(double(p.height_prior_var())));
        CHECK(std::abs(double(ev->first) - double(kCupTop)) <= 2.0 * sev);
        CHECK(ev->second > 0.0f and ev->second < p.height_prior_var());
    }

    // (5) floor-anchored is unchanged: a box on the FLOOR, through a floor span and a rests_on span at b = 0, σ_b² = 0, σ_c = 0. Its size
    //     (0.12 × 0.11, H 0.14: +1.3 prior sd) keeps every extent off apply_constraints' 0.10 m floor, so the comparison is not of two clamps.
    {
        const ts::SceneBox cup0{Eigen::Vector2f(kCupX, kCupY), 0.0f, 0.12f, 0.11f, 0.14f, 0.0f};
        rc::CountableBeliefParams pf = base_p, pr = base_p;
        pf.set_span({base_p.vertical_extent_m, false, 0.0f, 0.0f});
        pr.set_span({base_p.vertical_extent_m, true, 0.0f, 0.0f});
        pr.support_contact_sigma_m = 0.0f;
        const std::vector<View> v0 = views_of(cup0, {cup0}, pf);
        for (const auto& v : v0) CHECK(v.pts.size() >= 20);
        if (bad) { std::printf("of1_belief_test: no cloud rendered\n"); return 1; }
        rc::CountableBelief bf(seed_of(v0[0], pf), pf), br(seed_of(v0[0], pr), pr);
        for (const auto& v : v0) { bf.update(frame_of(v, pf)); br.update(frame_of(v, pr)); }
        const Eigen::Matrix<float, 6, 1> xf = bf.state().vec(), xr = br.state().vec();
        const Eigen::Matrix<float, 6, 6> Sf = bf.covariance(), Sr = br.covariance();
        std::printf("(5) floor (H %.6f w %.6f h %.6f) vs rests_on@0 (H %.6f w %.6f h %.6f)\n", xf(2), xf(3), xf(4), xr(2), xr(3), xr(4));
        CHECK(std::memcmp(xf.data(), xr.data(), sizeof(float) * 6) == 0);
        CHECK(std::memcmp(Sf.data(), Sr.data(), sizeof(float) * 36) == 0);
        CHECK(std::memcmp(bf.prior_cov_diag().data(), br.prior_cov_diag().data(), sizeof(float) * 6) == 0);
    }

    // (6) the bottom face carries σ_b² + σ_c²
    {
        const rc::CountableBelief bb(rc::CountableBeliefState{kCupX, kCupY, kCupTop, kCupW, kCupD, 0.0f}, p);
        rc::CountableFrame f;
        f.points = {Eigen::Vector3f(kCupX, kCupY, kPubTop - 0.01f),                         // under the base, centred: the bottom face's
                    Eigen::Vector3f(kCupX + 0.5f * kCupW + 0.01f, kCupY, 0.5f * (kPubTop + kCupTop))};   // beside a side face, mid-height
        f.R = {1e-4f, 1e-4f};
        bb.add_bottom_face_variance(f);
        const float v = p.support_base_var + p.support_contact_sigma_m * p.support_contact_sigma_m;
        std::printf("(6) R under the base %.6g (want %.6g), beside a side %.6g (want 1e-4)\n", f.R[0], 1e-4f + v, f.R[1]);
        CHECK(std::abs(f.R[0] - (1e-4f + v)) < 1e-3f * v);
        CHECK(f.R[1] == 1e-4f);
    }

    // (7) b > 0 sites in the belief: the SDF and the beam part stand on [b, H]
    {
        const rc::CountableBeliefState st{kCupX, kCupY, kCupTop, kCupW, kCupD, 0.0f};
        const rc::CountableBelief bb(st, p);
        const float d_below = bb.sdf_box(Eigen::Vector3f(kCupX, kCupY, kPubTop - 0.02f), st);
        const float d_mid   = bb.sdf_box(Eigen::Vector3f(kCupX, kCupY, 0.5f * (kPubTop + kCupTop)), st);
        std::printf("(7) sdf 2 cm under the base %.4f (want 0.02); at the body's centre %.4f (want -%.4f)\n", d_below, d_mid,
                    std::min({0.5f * kCupW, 0.5f * kCupD, 0.5f * (kCupTop - kPubTop)}));
        CHECK(std::abs(d_below - 0.02f) < 1e-5f);
        CHECK(std::abs(d_mid + std::min({0.5f * kCupW, 0.5f * kCupD, 0.5f * (kCupTop - kPubTop)})) < 1e-5f);
        const auto parts = bb.beam_parts_for_test(st);
        CHECK(not parts.empty());
        for (const auto& bp : parts)
        {
            const double z0 = bp.c.z() - bp.half.z(), z1 = bp.c.z() + bp.half.z();
            std::printf("    beam part z [%.4f, %.4f]\n", z0, z1);
            CHECK(std::abs(z0 - double(kPubTop)) < 1e-5 and std::abs(z1 - double(kCupTop)) < 1e-5);
        }
    }

    // (8) the birth plausibility marginalises the top over the candidates
    {
        rc::CountableBeliefParams q = p;
        q.class_p_label_true = 0.8f; q.class_alt_std_m = cfg.class_alt_std_m;
        q.birth_height_noise_m = cfg.birth_height_noise_m; q.birth_height_outlier_frac = cfg.birth_height_outlier_frac;
        const std::vector<Eigen::Vector3f>& pts = views[0].pts;
        const float top = rc::countable::robust_z_top(pts);
        const sup::Candidate floor{sup::Kind::floor, 0, 0.0f, 0.0f, Eigen::Vector2f::Zero(), 0.0f, Eigen::Vector2f::Zero(), false, 1.0f};
        const sup::Candidate tab{sup::Kind::node, 7, kPubTop, kPubSd * kPubSd, Eigen::Vector2f(0.0f, 0.0f), 0.0f, Eigen::Vector2f(0.6f, 0.4f), false, 0.8f};
        const sup::Candidate unm{sup::Kind::unmodelled, 0, cfg.support_block->unmodelled_mean_m,
                                 cfg.support_block->unmodelled_sd_m * cfg.support_block->unmodelled_sd_m, Eigen::Vector2f::Zero(), 0.0f,
                                 Eigen::Vector2f::Zero(), false, cfg.support_block->unmodelled_prior};
        const std::vector<sup::Candidate> only_floor{floor};
        const sup::State r_floor{{{sup::kFloorKey, 1.0f}}};
        const float P_floor = rc::CountableBelief::candidate_plausibility(pts, q, only_floor, r_floor);
        // the floor form on the same number: logit(π) + birth_height_log_evidence(top, own prior)
        rc::CountableBeliefParams q0 = q; q0.set_span({q.vertical_extent_m, true, 0.0f, 0.0f});
        const float P_ref = rc::countable::class_probability(rc::countable::logit(q.class_p_label_true) +
            rc::countable::birth_height_log_evidence(top, q0.class_shape_prior(), q.birth_height_noise_m, q.birth_height_outlier_frac, q.class_alt_std_m));
        const std::vector<sup::Candidate> cands{floor, tab, unm};
        const sup::Evidence e{Eigen::Vector2f(kCupX, kCupY), Eigen::Matrix2f::Identity() * 0.01f, std::nullopt};
        const sup::State r = sup::readout(cands, {h_own, sd_own * sd_own}, e, cfg.support_block->room_area_prior_m2);
        const float P_mix = rc::CountableBelief::candidate_plausibility(pts, q, cands, r);
        std::printf("(8) cloud top %.3f: P floor-only %.4g (floor form %.4g), P over {floor, table, unmodelled} %.4f\n", top, P_floor, P_ref, P_mix);
        CHECK(std::abs(P_floor - P_ref) < 1e-6f);
        // the cloud is EVIDENCE FOR the class once the table is a candidate (P above the bare label prior π_cls), and AGAINST it on the
        // floor alone, where only the outlier fraction ε explains a 0.86 m top: P = σ(logit π + log ε) to first order
        CHECK(P_mix > q.class_p_label_true);
        CHECK(P_floor < q.class_p_label_true);
    }

    // (9) review I2: the class factor scores the H data against the PRIOR-ONLY support readout (as the birth plausibility (8) does),
    // never against the base staged from a readout weighted by that same H. Shown on the agent's fallback set {floor, unmodelled}
    // (prior r_floor = 0.05 / 0.20; the posterior given a 0.855 top moves it to the unmodelled surface) and on the full set with a
    // table. The value the agent computes (sup::resting_class_log_evidence) must equal the prior-only one.
    {
        const auto& sb = *cfg.support_block;
        const sup::ClassHeight ch = sup::class_height(sb);
        const double area = sb.room_area_prior_m2;
        const Eigen::Vector2f xy(b.state().cx, b.state().cy);
        const Eigen::Matrix2f cov = b.covariance().topLeftCorner<2, 2>();
        rc::CountableBeliefParams cp = base_p;
        const auto lam_on = [&](const rc::countable::VerticalSpan& sp)
        {
            rc::CountableBeliefParams ip = cp;
            ip.set_span(sp);
            ip.support_contact_sigma_m = b.params().support_contact_sigma_m;
            return rc::countable::class_log_evidence(b.size_likelihood(), ip.class_shape_prior(), cfg.class_alt_std_m);
        };
        sup::Candidate tab = sup::Candidate{sup::Kind::node, 7, kPubTop, kPubSd * kPubSd, Eigen::Vector2f(0.0f, 0.0f), 0.0f,
                                            Eigen::Vector2f(0.6f, 0.4f), false, sup::node_prior(sb, 1)};
        const std::vector<std::vector<sup::Candidate>> sets{{sup::floor_candidate(sb), sup::unmodelled_candidate(sb)},
                                                            {sup::floor_candidate(sb), sup::unmodelled_candidate(sb), tab}};
        for (std::size_t i = 0; i < sets.size(); ++i)
        {
            const auto& cands = sets[i];
            sup::State rp, rq;
            const sup::Base pb = sup::candidate_base(rp, cands, ch, xy, cov, area);
            rc::countable::VerticalSpan prior_span = b.params().span(); prior_span.base_m = pb.mean; prior_span.base_var = pb.var;
            const rc::countable::VerticalSpan post_span = sup::stage_support(rq, cands, ch, sup::Evidence{xy, cov, b.height_evidence()}, area, b.params().span());
            const float lam_prior = lam_on(prior_span), lam_post = lam_on(post_span);
            const float lam_agent = sup::resting_class_log_evidence(b, cp, cands, ch, area, cfg.class_alt_std_m);
            std::printf("(9) set %zu: base prior-only %.4f ± %.4f, data-staged %.4f ± %.4f; Λ prior-only %.4f, data-staged %.4f, agent %.4f\n",
                        i, prior_span.base_m, std::sqrt(prior_span.base_var), post_span.base_m, std::sqrt(post_span.base_var), lam_prior,
                        lam_post, lam_agent);
            CHECK(lam_agent == lam_prior);
            if (i == 0) CHECK(std::abs(lam_post - lam_prior) > 0.1f);   // the fixture discriminates: the two stagings differ
        }
    }

    std::printf(bad ? "of1_belief_test: %d FAILED\n" : "of1_belief_test: all passed\n", bad);
    return bad ? 1 : 0;
}
