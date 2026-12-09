// sourced_prior_acceptance_test — PR1c acceptance, round 2 (re-review C-R1, I-R1, I-R2): LEAVE-ONE-SOURCE-OUT.
//
// Truth. Every truth is a PRODUCT SHEET the prior did not see: for each sheet s the prior is rebuilt from the OTHER sheets (the Student-t
// predictive of docs/superpowers/results/2026-12-06-pr1c-predictive-spreads.md, same procedure as the shipped numbers) and the engine is run on a
// scene built from sheet s's own dimensions. Nothing is drawn from the prior's own model, so a prior cannot win by construction.
//   chair : 11 sheets (chair-part-dims.md). H and the seat-top proportion q = seat_h/H are scored for all 11. w and h (overall footprint) only for the 4
//           sheets that give OVERALL W x D (Domino, Fenri, Casale, CH33T): n = 4 per DOF. The other sheets are rendered with their seat W x D + 0.04 m
//           (a rendering choice, not scored). The printed W x D order of Domino/Casale/CH33T is unlabelled in the source (see the spreads note): w, h are
//           scored in the order printed.
//   toilet: 7 products (5 manufacturer sheets of manufacturer-sizes.md + the 2 Kohler lengths): w = tank width (6 of 7), h = body depth (7), H = lid height (7).
//   LEAKAGE named: the part FRACTIONS (backrest h_f, tank y_f, ...) are the shipped ones, derived from the all-sheet means; only the size priors
//   (footprint, depth, height, q) are rebuilt leave-one-out. The shipped footprint uses n_eff = 4 chairs (nu = 3); a leave-one-out pool has 3 chairs
//   (nu = 2: undefined variance), so the held-in footprint uses n = the pooled NUMBERS (6, nu = 5), a LESS conservative prior than shipped.
//
// Views. A = all-sides (data dominate); B = front face only, every 7th point (the prior governs what is unseen). Slab: A uses each sheet's own cushion
//   where read (Lancaster 0.064/0.051/0.016/0.064), A0 fixes the model's own 0.053 (the slab confound for q).
//
// Statistic and bound, SET BEFORE THE RUN. Calibration = INTERVAL COVERAGE: the number of held-out truths inside the engine's 95% interval
//   (estimate +- 1.96 sd from the belief's covariance), per cell (class x view x slab x DOF). No mean NEES, no Gaussian bound: coverage has its stated
//   null Binomial(n, 0.95) for ANY truth distribution. A cell FAILS (too narrow) when P(Bin(n, 0.95) <= c) <= alpha = 0.05, i.e. c < k_min(n); k_min is
//   computed below. Too-wide is not a failure (the mean sd is printed). n <= 5 cells can reject but cannot establish calibration: say so, do not claim it.
//   ASSERTED cells (NEW prior): view A and A0: w, h, H (chair, toilet); view B: w. NOT asserted, REPORTED as KNOWN: chair q (the slab bimodality has no latent
//   in the model; A0 removes only part of it), B's h and H (an engine term sets those posterior sds, not the prior: AI2TopNoFloatPrecision pins H to the
//   observed top, AI2DepthUnobsPrecision pins h near its mean; out of PR1c's scope, see the re-review).
//   CONTROL, per cell and able to fail: every cell is also run with the OLD prior (902a59a4) and a WRONG prior (the NEW means shifted +4 predictive sd).
//   A cell is DISCRIMINATING when WRONG fails it. The test fails if NEW fails an asserted cell, or if WRONG fails NO asserted cell of a class (then
//   no cell can tell a right prior from a wrong one). OLD is compared per cell, not asserted.
// Run: LANG=es_ES.UTF-8 ./sourced_prior_acceptance_test
#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <unistd.h>
#include <random>
#include <string>
#include <vector>
#include "countable_belief.h"
#include "countable_config.h"
#include <genericworker.h>
#include "beam_fixture.h"

using namespace rc;
namespace fs = std::filesystem;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct Box { float cx, cy, z0, z1, hw, hd; };

// cwd = <root>/<cls>_concept, as the agent runs
static CountableBeliefParams params(const fs::path& root, const std::string& cls, const std::string& rel)
{
    fs::current_path(root / (cls + "_concept"));
    ConfigLoader cl; cl.load(rel);
    const rc::CountableConfig c = rc::load_countable_config(cl);
    CountableBeliefParams p;
    p.sigma_base_m = c.ai2_sigma_base_m;
    p.prior_footprint_m = c.ai2_prior_footprint_m; p.prior_footprint_std = c.ai2_prior_footprint_std;
    p.prior_depth_m = c.ai2_prior_depth_m; p.prior_depth_std = c.ai2_prior_depth_std;
    p.prior_height_m = c.ai2_prior_height_m; p.prior_height_std = c.ai2_prior_height_std;
    p.plaus_height_min = c.plaus_height_min; p.plaus_height_soft = c.plaus_height_soft;
    p.wall_flush_prior = 0.0f;
    p.room_axis_std = c.ai2_room_axis_std_deg * 0.017453293f;
    p.volatility_infer = c.ai2_volatility_infer;
    p.move_rate_per_day = c.move_rate_per_day; p.move_scale_m = c.move_scale_m; p.move_scale_rad = c.move_scale_rad;
    p.set_span(c.birth_span());   // the class seeds the instance span at birth (OF1)
    p.shape_parts = c.shape_parts; p.solid_parts = c.solid_parts; p.shape_proportions = c.shape_proportions;
    p.layer_spread_m = c.layer_spread_m;
    p.persistent = c.lidar_measures_on_gated;
    p.beam = rc::test::test_beam_config();
    return p;
}

// the OLD control: a root with the manifest dir symlinked file by file, chair/toilet manifests and the two configs replaced by 902a59a4's
static fs::path old_root(const fs::path& repo)
{
    const fs::path root = fs::temp_directory_path() / ("pr1c_old_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "common/concept_manifest"); fs::create_directories(root / "chair_concept/etc"); fs::create_directories(root / "toilet_concept/etc");
    for (const auto& e : fs::directory_iterator(repo / "common/concept_manifest"))
    {
        const auto n = e.path().filename().string();
        if (n == "chair.concept.toml" or n == "toilet.concept.toml") continue;
        fs::create_symlink(e.path(), root / "common/concept_manifest" / n);
    }
    const fs::path fx = repo / "countable_concept/tests/fixtures/pr1c_old";
    fs::copy_file(fx / "chair.concept.toml", root / "common/concept_manifest/chair.concept.toml");
    fs::copy_file(fx / "toilet.concept.toml", root / "common/concept_manifest/toilet.concept.toml");
    fs::copy_file(fx / "chair_countable.toml", root / "chair_concept/etc/countable.toml");
    fs::copy_file(fx / "toilet_config.toml", root / "toilet_concept/etc/config.toml");
    return root;
}

static bool inside(const std::vector<Box>& bs, const Eigen::Vector3f& p, float tol)
{
    for (const auto& b : bs)
        if (std::abs(p.x() - b.cx) < b.hw - tol and std::abs(p.y() - b.cy) < b.hd - tol and p.z() > b.z0 + tol and p.z() < b.z1 - tol) return true;
    return false;
}

// every outer face of every part (3 cm grid), minus points buried in another part; `keep` filters, `thin` keeps every k-th
static CountableFrame view(const std::vector<Box>& bs, const CountableBeliefParams& p, const std::function<bool(const Eigen::Vector3f&)>& keep, int thin)
{
    CountableFrame f;
    const float g = 0.03f;
    int n = 0;
    const auto add = [&](float x, float y, float z) {
        const Eigen::Vector3f q(x, y, z);
        if (inside(bs, q, 1e-3f) or not keep(q)) return;
        if (n++ % thin == 0) f.points.push_back(q);
    };
    for (const auto& b : bs)
    {
        const int nx = std::max(2, int(2 * b.hw / g)), ny = std::max(2, int(2 * b.hd / g)), nz = std::max(2, int((b.z1 - b.z0) / g));
        for (int i = 0; i < nx; ++i) for (int k = 0; k < nz; ++k)
            for (const float sy : {-1.0f, 1.0f}) add(b.cx - b.hw + 2 * b.hw * (i + 0.5f) / nx, b.cy + sy * (b.hd + 2e-3f), b.z0 + (b.z1 - b.z0) * (k + 0.5f) / nz);
        for (int j = 0; j < ny; ++j) for (int k = 0; k < nz; ++k)
            for (const float sx : {-1.0f, 1.0f}) add(b.cx + sx * (b.hw + 2e-3f), b.cy - b.hd + 2 * b.hd * (j + 0.5f) / ny, b.z0 + (b.z1 - b.z0) * (k + 0.5f) / nz);
        for (int i = 0; i < nx; ++i) for (int j = 0; j < ny; ++j)
            add(b.cx - b.hw + 2 * b.hw * (i + 0.5f) / nx, b.cy - b.hd + 2 * b.hd * (j + 0.5f) / ny, b.z1 + 2e-3f);
    }
    float top = 0.0f; for (const auto& q : f.points) top = std::max(top, q.z());
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = top;   // the observed top, not the truth's
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = Eigen::Vector2f(0.4f, -3.3f);   // in front (-y) of the truth at (0.4, -0.3)
    return f;
}

struct Truth { float w, h, H, q, slab, gap, inset; };   // chair
struct TTruth { float w, h, H, bowl_w, tank_d, bowl_top; };

static std::vector<Box> chair_boxes(const Truth& t, float cx, float cy)
{
    const float seat_top = t.q * t.H, under = seat_top - t.slab, leg = 0.04f;
    std::vector<Box> v;
    v.push_back({cx, cy - 0.5f * t.gap, under, seat_top, 0.5f * t.w, 0.5f * (t.h - t.gap)});
    v.push_back({cx, cy + 0.5f * t.h - 0.5f * t.gap, seat_top, t.H, 0.5f * t.w, 0.5f * t.gap});
    for (const float sx : {-1.0f, 1.0f}) for (const float sy : {-1.0f, 1.0f})
        v.push_back({cx + sx * (0.5f * t.w - t.inset - 0.5f * leg), cy + sy * (0.5f * t.h - t.inset - 0.5f * leg), 0.0f, under, 0.5f * leg, 0.5f * leg});
    return v;
}
static std::vector<Box> toilet_boxes(const TTruth& t, float cx, float cy)
{
    return {{cx, cy, 0.0f, t.bowl_top, 0.5f * t.bowl_w, 0.5f * t.h},
            {cx, cy + 0.5f * t.h - 0.5f * t.tank_d, t.bowl_top, t.H, 0.5f * t.w, 0.5f * t.tank_d}};
}

struct Fit { std::array<float, 4> z{}; std::array<bool, 4> ok{}; std::array<float, 4> sd{}, err{}; float H = 0, Htrue = 0, seat = 0, seat_true = 0, seat_sd = 0; };
// score (w, h, H, q); q only when the class has the proportion and `q_true` >= 0
static Fit run(const CountableBeliefParams& p, const std::vector<Box>& bs, float cx, float cy, float w, float h, float H, float q_true,
               const std::function<bool(const Eigen::Vector3f&)>& keep, int thin)
{
    CountableBelief b(CountableBeliefState{cx + 0.03f, cy - 0.02f, p.prior_height_m, p.prior_footprint_m, p.prior_depth_m > 0.0f ? p.prior_depth_m : p.prior_footprint_m, 0.0f}, p);
    b.set_room_interior(Eigen::Vector2f(cx, cy + 3.0f));
    const CountableFrame f = view(bs, p, keep, thin);
    for (int k = 0; k < 20; ++k) b.update(f);
    const auto& s = b.state(); const auto& S = b.covariance();
    Fit r;
    const float est[3] = {s.w, s.h, s.H}, tru[3] = {w, h, H}; const int idx[3] = {3, 4, 2};
    for (int d = 0; d < 3; ++d)
    {
        r.sd[d] = std::sqrt(std::max(0.0f, S(idx[d], idx[d]))); r.err[d] = est[d] - tru[d];
        r.ok[d] = std::isfinite(r.err[d]) and std::isfinite(r.sd[d]) and r.sd[d] > 0.0f; r.z[d] = r.ok[d] ? r.err[d] / r.sd[d] : 0.0f;
        CHECK(r.ok[d]);
    }
    if (q_true >= 0.0f and b.uses_q())
    {
        r.sd[3] = float(b.proportion_std(0)); r.err[3] = float(b.proportion_value(0)) - q_true;
        r.ok[3] = std::isfinite(r.err[3]) and r.sd[3] > 0.0f; r.z[3] = r.ok[3] ? r.err[3] / r.sd[3] : 0.0f;
    }
    r.H = s.H; r.Htrue = H; r.seat = float(b.uses_q() ? b.proportion_value(0) * s.H : 0.0); r.seat_true = q_true * H;
    r.seat_sd = float(b.uses_q() ? b.proportion_std(0) * s.H : 0.0);
    return r;
}


// ── Student-t predictive from a sample (the shipped procedure) ──
struct Pr { float m, sd; };
static Pr tpred(const std::vector<float>& v, int n_eff = -1)
{
    const int n = n_eff > 0 ? n_eff : int(v.size()), nu = n - 1;
    double m = 0; for (float x : v) m += x; m /= double(v.size());
    double ss = 0; for (float x : v) ss += (x - m) * (x - m);
    const double s = std::sqrt(ss / double(v.size() - 1)), scale = s * std::sqrt(1.0 + 1.0 / n);
    CHECK(nu > 2);
    return {float(m), float(scale * std::sqrt(double(nu) / double(nu - 2)))};
}

// smallest coverage count c such that P(Bin(n, 0.95) <= c-1) <= alpha: below it the cell fails
static int k_min(int n, double alpha = 0.05)
{
    double cdf = 0.0;
    for (int c = 0; c <= n; ++c)
    {
        cdf += std::exp(std::lgamma(n + 1.0) - std::lgamma(c + 1.0) - std::lgamma(n - c + 1.0) + c * std::log(0.95) + (n - c) * std::log(0.05));
        if (cdf > alpha) return c;   // P(X <= c) > alpha: c is still acceptable, c-1 was not
    }
    return n;
}

struct Cell { int c = 0, n = 0; double sd = 0; };   // coverage count, trials, summed sd
static void score(Cell& cell, const Fit& r, int d)
{
    if (not r.ok[d]) return;
    ++cell.n; cell.c += std::abs(r.z[d]) <= 1.96f; cell.sd += r.sd[d];
}

struct CSheet { const char* name; float H, seat_h, W, D, seat_w, seat_d, slab; };   // W, D < 0: overall footprint not on the sheet
struct TSheet { const char* name; float w, depth, H, bowl_w, tank_d, rim; };       // < 0 = not on the sheet

int main()
{
    std::setlocale(LC_ALL, "");
    const fs::path repo = fs::path(REPO_DIR);
    const fs::path oroot = old_root(repo);
    const float cx = 0.4f, cy = -0.3f;
    const auto all = [](const Eigen::Vector3f&) { return true; };
    const auto front = [](float y0) { return [y0](const Eigen::Vector3f& p) { return p.y() < y0 + 0.03f; }; };

    // chair-part-dims.md, the 11 sheets (slab: cushion read where given, else 0.053 = the model's own)
    const std::vector<CSheet> cs = {
        {"Lancaster 164CWWNVBKAS", 0.905f, 0.495f, -1, -1, 0.445f, 0.432f, 0.064f}, {"Lancaster 164CINDWHTAN", 0.813f, 0.451f, -1, -1, 0.386f, 0.386f, 0.053f},
        {"Lancaster 164KDCMCMFVCG", 0.857f, 0.451f, -1, -1, 0.508f, 0.419f, 0.051f}, {"Lancaster 164CMCMVCVBKD", 0.826f, 0.483f, -1, -1, 0.4175f, 0.432f, 0.016f},
        {"Lancaster 164CBSMVLBKD", 0.851f, 0.470f, -1, -1, 0.413f, 0.419f, 0.064f}, {"Crack Domino", 0.740f, 0.460f, 0.405f, 0.455f, 0.41f, 0.41f, 0.053f},
        {"Hammel Fenri", 0.750f, 0.460f, 0.530f, 0.465f, 0.53f, 0.43f, 0.053f}, {"Ethnicraft Casale", 0.800f, 0.460f, 0.457f, 0.521f, 0.457f, 0.427f, 0.053f},
        {"Ethnicraft Unda", 0.813f, 0.508f, -1, -1, 0.470f, 0.460f, 0.053f}, {"Carl Hansen CH33T", 0.740f, 0.440f, 0.550f, 0.480f, 0.55f, 0.427f, 0.053f},
        {"Ruge 110990", 0.711f, 0.480f, -1, -1, 0.511f, 0.480f, 0.053f}};
    // manufacturer-sizes.md (5, depth = front-from-wall minus gap) + the Kohler K-3519 / K-3979 lengths, widths, heights, tank depth
    const std::vector<TSheet> ts = {
        {"TOTO Drake", 0.494f, 0.680f, 0.775f, 0.355f, -1, 0.420f}, {"TOTO Nexus", -1, 0.690f, 0.814f, 0.368f, 0.185f, 0.410f},
        {"TOTO Dartmouth", 0.524f, 0.700f, 0.781f, 0.355f, 0.205f, 0.410f}, {"Gerber G0020311", 0.512f, 0.684f, 0.729f, 0.370f, -1, -1},
        {"FGI Easley", 0.445f, 0.715f, 0.790f, 0.356f, 0.205f, 0.432f}, {"Kohler K-3519", 0.540f, 0.765f, 0.794f, -1, 0.219f, -1},
        {"Kohler K-3979", 0.460f, 0.756f, 0.794f, -1, 0.219f, -1}};

    // per-cell tallies: [class][view A/A0/B][prior NEW/OLD/WRONG][dof w,h,H,q]
    enum { NEW, OLD, WRONG };
    Cell tally[2][3][3][4];
    const auto shifted = [](CountableBeliefParams p, float k, bool chair) {   // WRONG: every size mean moved +k predictive sd
        p.prior_footprint_m += k * p.prior_footprint_std; p.prior_depth_m += k * (p.prior_depth_std > 0.0f ? p.prior_depth_std : p.prior_footprint_std);
        p.prior_height_m += k * p.prior_height_std;
        if (chair and not p.shape_proportions.empty()) { auto& q = p.shape_proportions[0]; const float sd = (q.hi - q.lo) / std::sqrt(12.0f); q.lo += k * sd; q.hi += k * sd; }
        return p;
    };

    // ── chair ──
    const auto pn0 = params(repo, "chair", "etc/countable.toml");
    const auto po = params(oroot, "chair", "etc/countable.toml");
    std::vector<float> nums_all;   // the pooled overall numbers, 4 chairs x 2
    for (const auto& s : cs) if (s.W > 0.0f) { nums_all.push_back(s.W); nums_all.push_back(s.D); }
    for (std::size_t i = 0; i < cs.size(); ++i)
    {
        const auto& t = cs[i];
        std::vector<float> Hs, qs, nums;
        for (std::size_t j = 0; j < cs.size(); ++j) if (j != i) { Hs.push_back(cs[j].H); qs.push_back(cs[j].seat_h / cs[j].H); }
        for (std::size_t j = 0; j < cs.size(); ++j) if (j != i and cs[j].W > 0.0f) { nums.push_back(cs[j].W); nums.push_back(cs[j].D); }
        const Pr fp = t.W > 0.0f ? tpred(nums) : tpred(nums_all, 4), hp = tpred(Hs), qp = tpred(qs);
        auto pn = pn0;
        pn.prior_footprint_m = fp.m; pn.prior_footprint_std = fp.sd; pn.prior_depth_m = fp.m; pn.prior_depth_std = fp.sd;
        pn.prior_height_m = hp.m; pn.prior_height_std = hp.sd;
        if (not pn.shape_proportions.empty()) { pn.shape_proportions[0].lo = qp.m - std::sqrt(3.0f) * qp.sd; pn.shape_proportions[0].hi = qp.m + std::sqrt(3.0f) * qp.sd; }
        const auto pw = shifted(pn, 4.0f, true);
        const float w = t.W > 0.0f ? t.W : t.seat_w + 0.04f, h = t.W > 0.0f ? t.D : t.seat_d + 0.04f, q = t.seat_h / t.H;
        for (int vi = 0; vi < 3; ++vi)   // 0 = A (own slab), 1 = A0 (0.053), 2 = B
        {
            Truth tr{w, h, t.H, q, vi == 0 ? t.slab : 0.053f, h - t.seat_d, 0.0f};
            const auto bs = chair_boxes(tr, cx, cy);
            const auto fr = vi == 2 ? front(cy - 0.5f * h) : std::function<bool(const Eigen::Vector3f&)>(all);
            const int thin = vi == 2 ? 7 : 1;
            const CountableBeliefParams* ps[3] = {&pn, &po, &pw};
            for (int k = 0; k < 3; ++k)
            {
                const Fit r = run(*ps[k], bs, cx, cy, w, h, t.H, q, fr, thin);
                for (int d = 0; d < 4; ++d) if (d >= 2 or t.W > 0.0f) score(tally[0][vi][k][d], r, d);   // w, h only where the sheet gives overall W x D
            }
        }
    }
    // ── toilet ──
    const auto tn0 = params(repo, "toilet", "etc/config.toml");
    const auto to = params(oroot, "toilet", "etc/config.toml");
    for (std::size_t i = 0; i < ts.size(); ++i)
    {
        const auto& t = ts[i];
        std::vector<float> ws, ds, Hs;
        for (std::size_t j = 0; j < ts.size(); ++j) if (j != i) { if (ts[j].w > 0.0f) ws.push_back(ts[j].w); ds.push_back(ts[j].depth); Hs.push_back(ts[j].H); }
        const Pr wp = tpred(ws), dp = tpred(ds), hp = tpred(Hs);
        auto pn = tn0;
        pn.prior_footprint_m = wp.m; pn.prior_footprint_std = wp.sd; pn.prior_depth_m = dp.m; pn.prior_depth_std = dp.sd;
        pn.prior_height_m = hp.m; pn.prior_height_std = hp.sd;
        const auto pw = shifted(pn, 4.0f, false);
        const float w = t.w > 0.0f ? t.w : 0.496f;
        const TTruth tr{w, t.depth, t.H, t.bowl_w > 0.0f ? t.bowl_w : 0.361f, t.tank_d > 0.0f ? t.tank_d : 0.2066f, std::min(t.rim > 0.0f ? t.rim : 0.418f, t.H - 0.1f)};
        const auto bs = toilet_boxes(tr, cx, cy);
        for (int vi : {0, 2})   // A and B (the slab is a chair notion: A0 = A for the toilet and is not run)
        {
            const auto fr = vi == 2 ? front(cy - 0.5f * t.depth) : std::function<bool(const Eigen::Vector3f&)>(all);
            const CountableBeliefParams* ps[3] = {&pn, &to, &pw};
            for (int k = 0; k < 3; ++k)
            {
                const Fit r = run(*ps[k], bs, cx, cy, w, t.depth, t.H, -1.0f, fr, vi == 2 ? 7 : 1);
                for (int d = 0; d < 3; ++d) if (d > 0 or t.w > 0.0f) score(tally[1][vi][k][d], r, d);   // w only where the sheet gives the tank width
            }
        }
    }

    // ── report and assert ──
    const char* cls[2] = {"chair", "toilet"}; const char* vn[3] = {"A ", "A0", "B "}; const char* dn[4] = {"w", "h", "H", "q"};
    std::printf("INTERVAL COVERAGE of held-out truths in the engine's 95%% interval (count/n; PASS needs >= k_min(n), alpha 0.05 one-sided); mean sd in cm\n");
    std::printf("%-7s %-3s %-2s | %-17s | %-17s | %-17s | note\n", "class", "view", "dof", "NEW c/n  kmin  sd", "OLD c/n       sd", "WRONG c/n     sd");
    int asserted_wrong_fail[2] = {0, 0}, asserted_cells[2] = {0, 0}, asserted_new_pass[2] = {0, 0};
    for (int c = 0; c < 2; ++c) for (int vi = 0; vi < 3; ++vi) for (int d = 0; d < 4; ++d)
    {
        const Cell &n = tally[c][vi][NEW][d], &o = tally[c][vi][OLD][d], &w = tally[c][vi][WRONG][d];
        if (n.n == 0) continue;
        const bool asserted = d < 3 and (vi != 2 or d == 0);
        const int km = k_min(n.n);
        const bool pass = n.c >= km, owf = o.c < k_min(o.n), wf = w.c < k_min(w.n);
        const char* note = d == 3 ? "reported, not asserted: q (slab bimodality unmodelled; A0 removes only part)" : (vi == 2 and d > 0) ? "reported, not asserted: an engine term sets this sd (AI2TopNoFloatPrecision / AI2DepthUnobsPrecision)" : "";
        std::printf("%-7s %-3s %-2s | %2d/%-2d %s k%-2d %5.1f | %2d/%-2d %s  %5.1f | %2d/%-2d %s  %5.1f | %s%s%s\n", cls[c], vn[vi], dn[d], n.c, n.n, pass ? "ok  " : "FAIL", km,
                    100 * n.sd / n.n, o.c, o.n, owf ? "FAIL" : "ok  ", 100 * o.sd / o.n, w.c, w.n, wf ? "FAIL" : "ok  ", 100 * w.sd / w.n,
                    asserted ? "ASSERTED " : "", (asserted and wf) ? "discriminating " : "", note);
        if (asserted) { ++asserted_cells[c]; asserted_new_pass[c] += pass; asserted_wrong_fail[c] += wf; CHECK(pass); }
    }
    for (int c = 0; c < 2; ++c)
    {
        std::printf("%s: %d asserted cells, NEW passes %d, WRONG fails %d (discriminating)\n", cls[c], asserted_cells[c], asserted_new_pass[c], asserted_wrong_fail[c]);
        CHECK(asserted_wrong_fail[c] > 0);   // the control can fail: some asserted cell tells a wrong prior from a right one
    }
    fs::remove_all(oroot);
    std::printf(bad ? "sourced_prior_acceptance_test FAILED (%d)\n" : "sourced_prior_acceptance_test OK\n", bad);
    return bad ? 1 : 0;
}
