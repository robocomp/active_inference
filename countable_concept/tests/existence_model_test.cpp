// existence_model_test — EX1: the ONE existence model of a countable node (src/countable_existence_model.h), synthetic.
//
// The model under test is the header the agent runs, on the agent's own data: the chair's measured P_D-by-visibility table and
// residual clutter (common/concept_manifest/mask_pd_by_visibility.csv), its measured detector ACF (mask_acf_by_time.csv) and its
// manifest permanence (chair.concept.toml [prior.permanence]). Geometry is countable_pmb.h's (the same View / visibility / P_D
// quadrature the PMB birth runs on). Every expected number below is derived from the model's definitions in THIS file, never read
// back from a run; the only tolerances are arithmetic (double round-off) or a statistical interval fixed before running.
//
//   (1) occlusion HOLDS: a real chair behind furniture for 60 s keeps p, changed only by the permanence hazard r·e^(−hT)
//   (2) a phantom in full view decays at the per-frame rate the observation model predicts, and is deleted on the first frame its
//       published p underflows — not earlier
//   (3) a far chair (low P_D) loses existence more slowly than a near one, each at its own predicted rate
//   (4) calibration: over a synthetic population drawn from the model's own generative process (hazard, Markov detector, clutter),
//       the predicted p matches the empirical frequency in every bin within its binomial interval (family-wise α = 1e-3)
//   (5) the hazard bounds L: a chair confirmed for 10 minutes converges below log λ_hit + log(p_S/(1 − p_S)) — no clamp
//   (6) room containment: a node whose whole pose quadrature lies outside the room has in-room mass 0 and is not kept
//   (7) the blind angle: a real chair missed for 5 min from ONE viewpoint (the detector systematically misses it there) survives,
//       and is confirmed again by a look from another; the plain chain on the same looks would have deleted it
//   (8) a fresh view cell's first look IS the plain model's (the prior predictive of the cell is the table's P_D)
//   (9) the cost, stated: a phantom is deleted once it is looked at from enough cells (the robot circles it)
//  (10) the class factor relaxes to its prior π by the same hazard, and stays finite with no clamp
//
// Run: LANG=es_ES.UTF-8 ./existence_model_test
#include "countable_existence_model.h"
#include "../../common/capture_clock/mask_detection_table.h"
#include "permanence.h"

#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#ifndef REPO_DIR
#define REPO_DIR "../.."
#endif

namespace ex  = rc::countable::existence;
namespace pmb = rc::countable::pmb;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace
{
constexpr double kDt = 0.1;                          // the frame interval of every synthetic look (s)
constexpr float  kNoise = 0.20f;                     // chair Tracker.DetectionNoiseM (chair config) — the association kernel's R
constexpr float  kGate  = 9.0f;                      // Tracker.GateMahalanobis — the association region
const pmb::ClassBox kChair{0.50f, 0.465f, 0.0f, 0.905f};

struct World
{
    pmb::Rates r;
    rc::capture::LookAcf acf;
    std::vector<Eigen::Vector2f> poly{{0.0f, 0.0f}, {8.0f, 0.0f}, {8.0f, 8.0f}, {0.0f, 8.0f}};
    pmb::UndetectedGrid grid;
    double h = 0.0;          // the hazard the test derives itself from the manifest
    double rate = 0.0, scale = 0.0;
};

pmb::View view_at(Eigen::Vector2f cam, float heading)
{
    pmb::View v; v.cam = cam; v.heading = heading; v.hfov = 1.92f; return v;
}

double logit(double p) { return std::log(p / (1.0 - p)); }
double sig(double L) { return 1.0 / (1.0 + std::exp(-L)); }

// One look as the agent takes it: predict by the hazard, then the binary outcome's log LR. Returns the new prev.
// av = the room area in view this frame (the clutter's support), computed once per viewpoint as the agent does once per frame.
int look(const World& w, const pmb::View& v, double av, const Eigen::Vector2f& x, const Eigen::Matrix2f& P, bool hit, int prev,
         double& L, double* pd_out = nullptr)
{
    L = ex::predict(L, w.h, kDt);
    const float pd = pmb::P_D_marginal(w.r, v, kChair, w.poly, x, P);
    const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
    L += ex::look_log_lr(hit, pd, pf, prev, w.acf(kDt));
    if (pd_out) *pd_out = pd;
    return pd > 0.0f ? (hit ? 1 : -1) : 0;
}

// The model's per-frame miss decrement, written out here from its definition: Y a two-state chain on the outcome with stationary
// P(Y=1 | E) = q1 = P_D + (1 − P_D) p_f, P(Y=1 | ¬E) = q0 = p_f, and lag correlation ρ under both hypotheses.
double miss_step(double pd, double pf, int prev, double rho)
{
    const double q1 = pd + (1.0 - pd) * pf, q0 = pf;
    const auto given = [&](double q) { return prev > 0 ? q + rho * (1.0 - q) : prev < 0 ? q * (1.0 - rho) : q; };
    return std::log(1.0 - given(q1)) - std::log(1.0 - given(q0));
}
}  // namespace

int main()
{
    std::setlocale(LC_ALL, "");   // the agents' locale (CLAUDE.md): the parsers must not care
    World w;
    {
        const auto t = rc::capture::detection_table_or_generic(REPO_DIR "/common/concept_manifest/mask_pd_by_visibility.csv", "chair");
        CHECK(t.has_value());
        if (not t) return 1;
        w.r.pd = *t; w.r.lambda_fa = t->clutter_rate;
        const auto a = rc::capture::load_look_acf(REPO_DIR "/common/concept_manifest/mask_acf_by_time.csv", "chair", kDt);
        CHECK(a.has_value());
        if (not a) return 1;
        w.acf = a->acf;
        const auto pm = rc::manifest::permanence(REPO_DIR "/common/concept_manifest/chair.concept.toml");
        CHECK(pm.has_value());
        if (not pm) return 1;
        w.rate = pm->move_rate_per_day; w.scale = pm->move_scale_m;
        // the hazard written out: moves at rate/86400 per second, a move leaves the footprint when its displacement (isotropic
        // Gaussian, per-axis σ = move_scale) exceeds the inscribed radius R = short side / 2 — Rayleigh tail e^(−R²/2σ²)
        const double R = 0.5 * std::min(kChair.w, kChair.h);
        w.h = w.rate / 86400.0 * std::exp(-0.5 * R * R / (w.scale * w.scale));
        w.grid.set_polygon(w.poly, std::min(kChair.w, kChair.h), ex::kViewRes);   // the agent's A_view resolution
    }
    std::printf("chair: λ_fa %.4f /frame, ρ(%.1f s) %.3f, hazard %.3e /s (%.3f moves/day, scale %.2f m)\n",
                w.r.lambda_fa, kDt, w.acf(kDt), w.h, w.rate, w.scale);
    CHECK(std::abs(ex::hazard_per_s(w.rate, w.scale, std::min(kChair.w, kChair.h)) - w.h) <= 1e-12 * w.h);
    const Eigen::Matrix2f P = 0.05f * 0.05f * Eigen::Matrix2f::Identity();

    // ── (1) occlusion holds ────────────────────────────────────────────────────────────────────────────────────────
    {
        pmb::View v = view_at({0.5f, 4.0f}, 0.0f);
        // a cabinet between the camera and the chair, taller than the chair's band
        v.occluders.push_back({{Eigen::Vector2f{2.5f, 3.4f}, {3.5f, 3.4f}, {3.5f, 4.6f}, {2.5f, 4.6f}}, 0.0f, 1.2f});
        const Eigen::Vector2f x{6.0f, 4.0f};
        const double p0 = 0.9;
        double L = logit(p0), pd_seen = -1.0;
        int prev = 0;
        const double av = w.grid.view_area(v);
        for (int k = 0; k < 600; ++k) prev = look(w, v, av, x, P, false, prev, L, &pd_seen);   // 60 s of no mask
        const double expect = p0 * std::exp(-w.h * 600 * kDt);                              // survival only: r·e^(−hT)
        std::printf("(1) occluded 60 s: P_D %.3f, p %.6f -> %.6f (expected %.6f)\n", pd_seen, p0, sig(L), expect);
        CHECK(pd_seen == 0.0);
        CHECK(std::abs(sig(L) - expect) <= 1e-9);
        CHECK(sig(L) < p0);                                                                 // the hazard did act
        CHECK(ex::keep(ex::p_of(L)));
    }

    // ── (2) a phantom seen through: the predicted rate, and deletion exactly where L < 0 (owner 12-19; was: at underflow) ─────────────────────────
    {
        const pmb::View v = view_at({0.5f, 4.0f}, 0.0f);
        const Eigen::Vector2f x{2.5f, 4.0f};
        const double pd = pmb::P_D_marginal(w.r, v, kChair, w.poly, x, P);
        const double av = w.grid.view_area(v);
        const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
        const double rho = w.acf(kDt);
        double L = 0.0, Le = 0.0;
        int prev = 0, prev_e = 0, n_model = -1, n_expect = -1;
        for (int k = 0; k < 20000 and (n_model < 0 or n_expect < 0); ++k)
        {
            prev = look(w, v, av, x, P, false, prev, L);
            Le = ex::predict(Le, w.h, kDt) + miss_step(pd, pf, prev_e, rho);   // the hazard step is (1)'s, verified there
            prev_e = -1;
            if (n_model < 0 and not ex::keep(ex::p_of(L))) n_model = k + 1;
            if (n_expect < 0 and not (1.0f / (1.0f + std::exp(-static_cast<float>(Le))) >= 0.5f)) n_expect = k + 1;   // owner 12-19: L < 0
            if (k == 9) { std::printf("(2) phantom at 2 m: P_D %.3f p_f %.4f ρ %.3f; after 1 s L %.3f (expected %.3f, diff %.2e)\n", pd, pf, rho, L, Le, L - Le);
                          CHECK(std::abs(L - Le) <= 1e-5 * std::max(1.0, std::abs(Le))); }   // float round-off: the chain (pmb::p_det_given) is float
        }
        std::printf("(2) deleted after %d frames (%.1f s); the model's own rate says %d\n", n_model, n_model * kDt, n_expect);
        CHECK(pd > 0.9);
        CHECK(n_model > 0 and n_model == n_expect);
        CHECK(miss_step(pd, pf, -1, rho) < 0.0);
    }

    // ── (3) far vs near ───────────────────────────────────────────────────────────────────────────────────────────
    {
        const pmb::View v = view_at({0.5f, 4.0f}, 0.0f);
        const Eigen::Vector2f near{2.0f, 4.0f}, far{7.5f, 4.0f};
        const double av = w.grid.view_area(v);
        const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
        double Ln = logit(0.9), Lf = logit(0.9), pdn = 0.0, pdf = 0.0;
        int pn = 0, pfv = 0;
        for (int k = 0; k < 20; ++k) { pn = look(w, v, av, near, P, false, pn, Ln, &pdn); pfv = look(w, v, av, far, P, false, pfv, Lf, &pdf); }
        const double dn = Ln - logit(0.9), df = Lf - logit(0.9);
        const double rho = w.acf(kDt);
        const double en = miss_step(pdn, pf, 0, rho) + 19.0 * miss_step(pdn, pf, -1, rho);
        const double ef = miss_step(pdf, pf, 0, rho) + 19.0 * miss_step(pdf, pf, -1, rho);
        std::printf("(3) 2 s of misses: near P_D %.3f dL %.3f (model %.3f) | far P_D %.3f dL %.3f (model %.3f)\n", pdn, dn, en, pdf, df, ef);
        CHECK(pdf < pdn);
        CHECK(dn < df and df < 0.0);
        CHECK(std::abs(dn - en) <= 1e-3 and std::abs(df - ef) <= 1e-3);   // the 20 hazard steps (< 1e-4 nats) are the only difference
    }

    // ── (4) calibration over a synthetic population ───────────────────────────────────────────────────────────────
    {
        std::mt19937_64 rng(20261210);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        // A hazard large enough that objects actually leave inside the window, and the model told the same: the generative process
        // is the model's (the test checks the arithmetic implements it, not that the world is the model).
        World wc = w;
        wc.h = 0.02;
        const double rho = wc.acf(kDt);
        constexpr int kObjects = 20000, kBins = 10;
        std::vector<double> sum_p(kBins, 0.0);
        std::vector<long> n(kBins, 0), k_true(kBins, 0);
        const Eigen::Matrix2f Pc = 1e-4f * Eigen::Matrix2f::Identity();
        for (int o = 0; o < kObjects; ++o)
        {
            const Eigen::Vector2f x{static_cast<float>(1.0 + 6.0 * U(rng)), static_cast<float>(1.0 + 6.0 * U(rng))};
            bool E = U(rng) < 0.5;
            double L = 0.0;
            int prev = 0, prev_g = 0;
            const int T = 1 + static_cast<int>(300 * U(rng));
            pmb::View v;
            double av = 0.0;
            for (int t = 0; t < T; ++t)
            {
                if (t % 50 == 0)   // the robot moves on every 5 s: a new viewpoint (sometimes the object is out of view)
                    v = view_at({static_cast<float>(0.3 + 7.4 * U(rng)), static_cast<float>(0.3 + 7.4 * U(rng))},
                                static_cast<float>(2.0 * M_PI * U(rng)));
                if (t % 50 == 0) av = wc.grid.view_area(v);
                if (E and U(rng) < -std::expm1(-wc.h * kDt)) E = false;                 // the object leaves (absorbing)
                const double pd = pmb::P_D_marginal(wc.r, v, kChair, wc.poly, x, Pc);
                const double pf = ex::p_false(wc.r.lambda_fa, av, Pc + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
                const double q = E ? pd + (1.0 - pd) * pf : pf;
                const double qc = prev_g > 0 ? q + rho * (1.0 - q) : prev_g < 0 ? q * (1.0 - rho) : q;
                const bool y = U(rng) < qc;
                prev_g = pd > 0.0 ? (y ? 1 : -1) : 0;
                prev = look(wc, v, av, x, Pc, y, prev, L);
            }
            const double p = sig(L);
            const int b = std::min(kBins - 1, static_cast<int>(p * kBins));
            sum_p[b] += p; ++n[b]; k_true[b] += E ? 1 : 0;
        }
        // Wilson score interval per bin, two-sided, Bonferroni over the bins: family-wise α = 1e-3 ⇒ per bin 1e-4, z = Φ⁻¹(1 − 5e-5)
        constexpr double z = 3.8906;
        int bins_used = 0;
        for (int b = 0; b < kBins; ++b)
        {
            if (n[b] == 0) continue;
            ++bins_used;
            const double nn = n[b], ph = k_true[b] / nn, pm = sum_p[b] / nn;
            const double c = (ph + z * z / (2 * nn)) / (1 + z * z / nn);
            const double hw = z * std::sqrt(ph * (1 - ph) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn);
            const bool ok = pm >= c - hw and pm <= c + hw;
            std::printf("(4) bin %d: n %6ld  predicted %.3f  empirical %.3f  [%.3f, %.3f] %s\n", b, n[b], pm, ph, c - hw, c + hw, ok ? "" : "<-- FAIL");
            CHECK(ok);
        }
        CHECK(bins_used >= 5);   // the population spans the range (not all objects at one p)
    }

    // ── (5) the hazard bounds L (no clamp) ────────────────────────────────────────────────────────────────────────
    {
        const pmb::View v = view_at({0.5f, 4.0f}, 0.0f);
        const Eigen::Vector2f x{2.5f, 4.0f};
        const double pd = pmb::P_D_marginal(w.r, v, kChair, w.poly, x, P);
        const double av = w.grid.view_area(v);
        const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
        const double rho = w.acf(kDt), q1 = pd + (1 - pd) * pf, q0 = pf;
        const double lam = (q1 + rho * (1 - q1)) / (q0 + rho * (1 - q0));        // a hit after a hit
        const double pS = std::exp(-w.h * kDt);
        const double bound = std::log(lam) + std::log(pS / (1.0 - pS));          // odds after predict ≤ p_S/(1 − p_S)
        double L = 0.0, L_prev = 0.0;
        int prev = 0;
        for (int k = 0; k < 6000; ++k) { L_prev = L; prev = look(w, v, av, x, P, true, prev, L); }
        std::printf("(5) confirmed 10 min: L %.4f (bound %.4f), last step %.2e\n", L, bound, L - L_prev);
        CHECK(std::isfinite(L) and L > 10.0);
        CHECK(L <= bound);
        CHECK(std::abs(L - L_prev) <= 1e-9 * L);
    }

    // ── (6) room containment ──────────────────────────────────────────────────────────────────────────────────────
    {
        const float m_out = ex::in_room_mass(w.poly, {-1.0f, 4.0f}, P), m_in = ex::in_room_mass(w.poly, {4.0f, 4.0f}, P);
        const float m_edge = ex::in_room_mass(w.poly, {0.1f, 4.0f}, 0.2f * 0.2f * Eigen::Matrix2f::Identity());
        std::printf("(6) in-room mass: outside %.3f inside %.3f straddling %.3f\n", m_out, m_in, m_edge);
        CHECK(m_out == 0.0f and m_in == 1.0f and m_edge > 0.0f and m_edge < 1.0f);
        CHECK(not ex::keep(ex::p_of(5.0) * m_out));
        CHECK(ex::keep(ex::p_of(5.0) * m_edge));
    }

    // ── (7) the blind angle ───────────────────────────────────────────────────────────────────────────────────────
    {
        const Eigen::Vector2f x{4.0f, 4.0f};
        const pmb::View va = view_at({2.0f, 4.0f}, 0.0f);                 // the blind view: 2 m west of the chair, looking east
        const pmb::View vb = view_at({4.0f, 2.0f}, static_cast<float>(M_PI / 2));   // another: 2 m south, looking north
        const double ava = w.grid.view_area(va), avb = w.grid.view_area(vb);
        const double rho = w.acf(kDt);
        // a chair the robot has confirmed for 10 minutes from view B first (it EXISTS; L near its hazard bound, as in (5))
        double L = 0.0, Lc = 0.0;
        int prev = 0, prevc = 0;
        std::map<int, ex::ViewDetect> cells;
        const auto cell_look = [&](const pmb::View& v, double av, bool hit, int& pv, double& Lx)
        {
            Lx = ex::predict(Lx, w.h, kDt);
            const double pd = pmb::P_D_marginal(w.r, v, kChair, w.poly, x, P);
            const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
            const int k = ex::view_cell(v.cam, x, w.r.pd);
            Lx += ex::look_log_lr_cell(hit, pd, ex::cell_reference_pd(w.r.pd, k), pf, pv, rho, cells[k]);
            pv = ex::next_run(hit, pd);
            return k;
        };
        for (int k = 0; k < 6000; ++k) { cell_look(vb, avb, true, prev, L); prevc = look(w, vb, avb, x, P, true, prevc, Lc); }
        const int kb = ex::view_cell(vb.cam, x, w.r.pd);
        std::printf("(7) confirmed from B (cell %d) 10 min: L %.3f (plain chain %.3f)\n", kb, L, Lc);
        CHECK(L > 5.0);
        // 5 minutes of misses from view A, in full view at 2 m (table P_D high there): the detector is blind from A
        double pd_a = 0.0;
        int ka = -1;
        bool plain_deleted = false;
        for (int k = 0; k < 3000; ++k)
        {
            ka = cell_look(va, ava, false, prev, L);
            prevc = look(w, va, ava, x, P, false, prevc, Lc, &pd_a);
            plain_deleted = plain_deleted or not ex::keep(ex::p_of(Lc));
        }
        const double m_a = ex::cell_reference_pd(w.r.pd, ka);
        const double d_a = ex::cell_mean_d(&cells[ka], m_a);
        std::printf("(7) 5 min blind from A (cell %d, P_D %.3f, m %.3f): L %.3f p %.4f; cell A's E[d] %.4f; plain chain deleted: %s\n",
                    ka, pd_a, m_a, L, ex::p_of(L), d_a, plain_deleted ? "yes" : "no");
        CHECK(ka != kb);
        CHECK(pd_a > 0.9);                       // A is a good view by the table: the systematic miss is not in it
        CHECK(plain_deleted);                    // the scenario is the hard one: the chain alone deletes a real chair
        // Owner ruling 12-19 (option 2, delete when L < 0): five minutes of misses from a view the table calls good is evidence of
        // absence, and the node goes, the cost the owner accepted ("an object seen and then missed for a while from a good viewpoint
        // would go"); the view model still slows it (L −7 here against the plain chain's underflow) and the next hits re-birth it.
        CHECK(not ex::keep(ex::p_of(L)));
        CHECK(d_a < 0.1 * m_a);                  // because the misses went into A's detectability
        // then seen again, from B: one second of hits
        for (int k = 0; k < 10; ++k) cell_look(vb, avb, true, prev, L);
        std::printf("(7) then 1 s of hits from B: L %.3f p %.4f\n", L, ex::p_of(L));
        CHECK(ex::p_of(L) > 0.5);
    }

    // ── (8) a fresh cell's first look is the plain model's ────────────────────────────────────────────────────────
    {
        const pmb::View v = view_at({0.5f, 4.0f}, 0.0f);
        const double av = w.grid.view_area(v), rho = w.acf(kDt);
        double worst = 0.0;
        for (const float xx : {1.5f, 2.5f, 4.5f, 7.5f})
        {
            const Eigen::Vector2f x{xx, 4.0f};
            const double pd = pmb::P_D_marginal(w.r, v, kChair, w.poly, x, P);
            const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
            const int k = ex::view_cell(v.cam, x, w.r.pd);
            const double m = ex::cell_reference_pd(w.r.pd, k);
            if (pd > m) continue;                // the flagged min(1, pd/m) guard would act: not the identity under test
            for (const bool hit : {false, true})
            {
                ex::ViewDetect vd{};
                const double a = ex::look_log_lr_cell(hit, pd, m, pf, 0, rho, vd), b = ex::look_log_lr(hit, pd, pf, 0, rho);
                worst = std::max(worst, std::abs(a - b) / std::max(1.0, std::abs(b)));
            }
            CHECK(std::abs(ex::cell_p_detect(pd, m, nullptr) - pd) <= 1e-3 * pd);   // E[d]·s = m·pd/m, to the quadrature
        }
        std::printf("(8) fresh cell vs plain model, worst relative LR difference %.2e\n", worst);
        CHECK(worst <= 1e-3);                    // the logit quadrature of a Beta mean (64 nodes), not a fit
    }

    // ── (9) a phantom circled by the robot is deleted ──────────────────────────────────────────────────────────────
    {
        const Eigen::Vector2f x{4.0f, 4.0f};
        const double rho = w.acf(kDt);
        std::map<int, ex::ViewDetect> cells;
        double L = 0.0;
        int prev = 0, frames = -1;
        std::vector<pmb::View> views;
        std::vector<double> avs;
        for (const float rad : {1.5f, 3.0f})
            for (int s = 0; s < ex::kAspectSectors; ++s)
            {
                const float a = (s + 0.5f) * 2.0f * static_cast<float>(M_PI) / ex::kAspectSectors;
                const Eigen::Vector2f cam = x + rad * Eigen::Vector2f{std::cos(a), std::sin(a)};
                views.push_back(view_at(cam, a + static_cast<float>(M_PI)));
                avs.push_back(w.grid.view_area(views.back()));
            }
        constexpr int kPerView = 100;            // 10 s at each standpoint
        for (int t = 0; t < 36000 and frames < 0; ++t)   // at most one hour
        {
            const std::size_t i = static_cast<std::size_t>(t / kPerView) % views.size();
            L = ex::predict(L, w.h, kDt);
            const double pd = pmb::P_D_marginal(w.r, views[i], kChair, w.poly, x, P);
            const double pf = ex::p_false(w.r.lambda_fa, avs[i], P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
            const int k = ex::view_cell(views[i].cam, x, w.r.pd);
            L += ex::look_log_lr_cell(false, pd, ex::cell_reference_pd(w.r.pd, k), pf, prev, rho, cells[k]);
            prev = ex::next_run(false, pd);
            if (not ex::keep(ex::p_of(L))) frames = t + 1;
        }
        std::printf("(9) phantom circled (16 standpoints, 10 s each): deleted after %d frames (%.0f s, %zu cells)\n",
                    frames, frames * kDt, cells.size());
        CHECK(frames > 0);
    }

    // ── (10) the class factor relaxes to its prior by the same hazard ─────────────────────────────────────────────
    {
        const double Lpi = logit(0.7), T = 3600.0;
        for (const double L0 : {-30.0, 0.0, 30.0})
        {
            const double L = ex::predict_to_prior(L0, Lpi, w.h, T);
            const double expect = std::exp(-w.h * T) * sig(L0) + (1.0 - std::exp(-w.h * T)) * 0.7;
            std::printf("(10) class L %.1f -> %.4f after 1 h (p %.6f, expected %.6f)\n", L0, L, sig(L), expect);
            CHECK(std::isfinite(L) and std::abs(sig(L) - expect) <= 1e-9);
        }
        CHECK(std::abs(ex::predict_to_prior(1e3, Lpi, w.h, 1e9) - Lpi) <= 1e-6);   // long enough: the prior, from any start
    }

    // ── (11)–(15) LS1: the line of sight is a continuous VISIBLE SHARE, not a centre ray ──────────────────────────
    // The share of the object's silhouette (columns across its square-on extent × its vertical band) that no occluder hides, each
    // occluder weighted by its existence; walls hide with certainty. P_D = table(fov, range) × share.
    {
        const Eigen::Vector2f cam{0.5f, 4.0f}, x{5.0f, 4.0f};
        const Eigen::Matrix2f P0 = Eigen::Matrix2f::Zero();   // the mean alone: the share is exact, no quadrature blur
        const auto box_at = [](float x0, float x1, float y0, float y1, float z0, float z1, float p)
        { pmb::Occluder o{{Eigen::Vector2f{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}}, z0, z1}; o.p = p; return o; };
        const pmb::View free_v = view_at(cam, 0.0f);
        const double pd_free = pmb::P_D_marginal(w.r, free_v, kChair, w.poly, x, P0);
        CHECK(pd_free > 0.5);

        // (11) half hidden behind a table whose top is half the chair's height (camera level with everything: orthographic)
        pmb::View half_v = free_v;
        half_v.occluders.push_back(box_at(2.5f, 3.5f, 3.0f, 5.0f, 0.0f, 0.5f * kChair.z1, 1.0f));
        const double pd_half = pmb::P_D_marginal(w.r, half_v, kChair, w.poly, x, P0);
        std::printf("(11) half behind a table: P_D %.4f vs unoccluded %.4f (ratio %.4f, expected 0.5)\n", pd_half, pd_free, pd_half / pd_free);
        CHECK(std::abs(pd_half / pd_free - 0.5) <= 1e-4);
        // a hit there is evidence FOR existence, not an impossible event carrying LR = 1
        const double av = w.grid.view_area(half_v);
        const double pf = ex::p_false(w.r.lambda_fa, av, P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
        const double lr_hit = ex::look_log_lr(true, pd_half, pf, 0, 0.0);
        CHECK(lr_hit > 0.0 and std::isfinite(lr_hit));
        CHECK(std::abs(lr_hit - std::log((pd_half + (1.0 - pd_half) * pf) / pf)) <= 1e-4);
        // the same table seen from a camera at 1.2 m: the table's shadow on the chair ends BELOW its top (perspective), at
        // z = 1.2 − (1.2 − 0.75)/t_out with t_out = (3.5 − 0.5)/(5 − 0.5) the far edge's share of the ray
        pmb::View persp_v = free_v;
        persp_v.cam_z = 1.2f;
        persp_v.occluders.push_back(box_at(2.5f, 3.5f, 3.0f, 5.0f, 0.0f, 0.75f, 1.0f));
        const double t_out = 3.0 / 4.5, shadow_top = 1.2 - 0.45 / t_out;
        const double pd_persp = pmb::P_D_marginal(w.r, persp_v, kChair, w.poly, x, P0);
        std::printf("(11) perspective (camera 1.2 m, table 0.75 m): ratio %.4f, expected %.4f\n", pd_persp / pd_free, 1.0 - shadow_top / kChair.z1);
        CHECK(std::abs(pd_persp / pd_free - (1.0 - shadow_top / kChair.z1)) <= 1e-4);

        // (12) fully hidden still gives P_D = 0 exactly (occlusion HOLDS), orthographic and in perspective
        pmb::View full_v = free_v;
        full_v.occluders.push_back(box_at(2.5f, 3.5f, 3.0f, 5.0f, 0.0f, 1.2f, 1.0f));
        CHECK(pmb::P_D_marginal(w.r, full_v, kChair, w.poly, x, P) == 0.0f);
        full_v.cam_z = 1.2f;
        full_v.occluders.back().z1 = 2.5f;   // a wardrobe, above the camera
        CHECK(pmb::P_D_marginal(w.r, full_v, kChair, w.poly, x, P) == 0.0f);
        pmb::View unk_v = free_v;            // an occluder of unknown height hides every height (the HOLD direction)
        unk_v.occluders.push_back(box_at(2.5f, 3.5f, 3.0f, 5.0f, 0.0f, 0.0f, 1.0f));
        CHECK(pmb::P_D_marginal(w.r, unk_v, kChair, w.poly, x, P) == 0.0f);

        // (13) an occluder that exists with p = 0.5 hides half as much as a certain one
        pmb::View half_full = free_v, half_half = free_v;
        half_full.occluders.push_back(box_at(2.5f, 3.5f, 3.0f, 5.0f, 0.0f, 1.2f, 0.5f));
        half_half.occluders.push_back(box_at(2.5f, 3.5f, 3.0f, 5.0f, 0.0f, 0.5f * kChair.z1, 0.5f));
        const double r_full = pmb::P_D_marginal(w.r, half_full, kChair, w.poly, x, P0) / pd_free;
        const double r_half = pmb::P_D_marginal(w.r, half_half, kChair, w.poly, x, P0) / pd_free;
        std::printf("(13) p=0.5 occluders: full-height hides %.4f (expected 0.5), half-height hides %.4f (expected 0.25)\n", 1.0 - r_full, 1.0 - r_half);
        CHECK(std::abs((1.0 - r_full) - 0.5) <= 1e-4);
        CHECK(std::abs((1.0 - r_half) - 0.25) <= 1e-4);
        // two certain occluders over the SAME band hide it once (the union, not the product)
        pmb::View twice = half_v;
        twice.occluders.push_back(box_at(3.6f, 4.0f, 3.0f, 5.0f, 0.0f, 0.5f * kChair.z1, 1.0f));
        CHECK(std::abs(pmb::P_D_marginal(w.r, twice, kChair, w.poly, x, P0) / pd_free - 0.5) <= 1e-4);

        // (14) walls stay hard occluders: a partition wall between the camera and the chair hides it entirely
        const std::vector<Eigen::Vector2f> notch{{0.0f, 0.0f}, {8.0f, 0.0f}, {8.0f, 8.0f}, {3.2f, 8.0f}, {3.2f, 2.0f}, {2.8f, 2.0f},
                                                 {2.8f, 8.0f}, {0.0f, 8.0f}};
        CHECK(pmb::P_D_marginal(w.r, free_v, kChair, notch, x, P) == 0.0f);

        // (15) the cost: the agent's case, 9 quadrature nodes × 12 occluders (≈ a furnished room), per node per frame
        pmb::View busy = view_at(cam, 0.0f);
        busy.cam_z = 1.2f;
        for (int k = 0; k < 12; ++k)
        {
            const float ox = 1.2f + 0.55f * k, oy = (k % 2) ? 2.4f : 5.2f;
            busy.occluders.push_back(box_at(ox, ox + 0.4f, oy, oy + 0.6f, 0.0f, 0.5f + 0.1f * k, 0.3f + 0.05f * k));
        }
        busy.occluders.push_back(box_at(2.5f, 3.5f, 3.5f, 4.2f, 0.0f, 0.75f, 0.9f));
        const Eigen::Matrix2f Pq = 0.15f * 0.15f * Eigen::Matrix2f::Identity();
        constexpr int kN = 20000;
        double acc = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < kN; ++k) acc += pmb::P_D_marginal(w.r, busy, kChair, w.poly, x + Eigen::Vector2f{0.0f, 1e-5f * (k % 7)}, Pq);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kN;
        std::printf("(15) cost: %.2f us per node per frame (P_D_marginal, 13 occluders, mean P_D %.3f)\n", us, acc / kN);
    }

    std::printf(bad ? "existence_model_test: %d FAILED\n" : "existence_model_test: all passed\n", bad);
    return bad ? 1 : 0;
}
