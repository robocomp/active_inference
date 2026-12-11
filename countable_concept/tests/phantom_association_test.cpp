// phantom_association_test — PH1: each mask is explained ONCE. A duplicate node next to a real chair, both in view.
//
// The existence model's outcome Y is the TRACKER's association (a mask of this class was associated to the node, or not). Under
// "this node does not exist" (¬E) a mask can still be associated to it from two sources: residual clutter (p_f) and — the term the
// EX1 model lacked — the masks of a NEIGHBOURING node of the same class whose centroid falls nearer this node (the tracker sends every
// mask to its lowest-cost gated node). Without that term a duplicate 0.5 m from a real chair reads each stolen mask as ~7 nats of
// evidence that it exists (P(hit | ¬E) = p_f ≈ 5e-4), and is CONFIRMED by its twin's masks.
//
// Generative process = the model's own stated noise: a mask's centroid ~ N(x̂, P + R²I), R = Tracker.DetectionNoiseM; the detector a
// chain at the class table's P_D with the class ACF; association by the AGENT'S tracker (rc::InstanceTracker with the countable
// parameters: χ² gate, NLL cost, several masks per node). Tolerances are statistical intervals fixed before running (z = 3.8906,
// two-sided α = 1e-4 per check) or arithmetic; nothing is read back from a run.
//
//   (1) the association share P(a mask of j goes to i) the model computes matches the tracker's frequency (Wilson interval), for an
//       equal-covariance pair, an unfitted (wide) duplicate, and an isolated node (closed form 1 − e^(−γ/2))
//   (2) a duplicate 0.5 m from a real chair, both in full view, looked at for 60 s at 10 Hz from ONE place (the agent's ρ): its
//       existence FALLS (mean ΔL < 0 with its interval), the real chair's RISES — the real one explains the masks
//   (3) the phantom decays at the model's PREDICTED rate: Σ (ΔL − E[ΔL | ¬E, history]) has mean 0 over independent runs (ρ = 0, so
//       the generative chain is exactly the model's), for the duplicate and for an isolated phantom (control)
//
// Run: LANG=es_ES.UTF-8 ./phantom_association_test
#include "countable_existence_model.h"
#include "../../common/capture_clock/mask_detection_table.h"
#include "../../common/instance_tracker/instance_tracker.h"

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
constexpr double kDt = 0.1;
constexpr float  kNoise = 0.20f;      // chair Tracker.DetectionNoiseM
constexpr float  kGate  = 9.0f;       // chair Tracker.GateMahalanobis
constexpr double kZ = 3.8906;         // fixed before running: two-sided α = 1e-4 per interval
const pmb::ClassBox kChair{0.50f, 0.465f, 0.0f, 0.905f};

double sig(double L) { return 1.0 / (1.0 + std::exp(-L)); }

rc::TrackerParams tracker_params()
{   // countable_tracker_core.h tracker_params(): the association half
    rc::TrackerParams tp;
    tp.gate_mahalanobis = kGate;
    tp.detection_noise_m = kNoise;
    tp.multi_det_per_track = true;
    tp.nll_cost = true;
    return tp;
}

struct Wilson { double lo, hi; };
Wilson wilson(long k, long n, double z)
{
    const double p = double(k) / double(n), z2 = z * z, d = 1.0 + z2 / n;
    const double c = (p + z2 / (2.0 * n)) / d, h = z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * double(n) * n)) / d;
    return {c - h, c + h};
}

// The tracker's empirical share: masks drawn at node `from`'s kernel N(x, P + R²I), associated against all nodes.
std::vector<long> tracker_counts(const std::vector<Eigen::Vector2f>& x, const std::vector<Eigen::Matrix2f>& P, int from, long n,
                                 std::mt19937_64& rng)
{
    rc::InstanceTracker trk;
    trk.set_params(tracker_params());
    std::vector<rc::TrackView> tracks(x.size());
    for (std::size_t k = 0; k < x.size(); ++k) { tracks[k].id = k + 1; tracks[k].xy = x[k]; tracks[k].cov = P[k]; tracks[k].has_cov = true; }
    const Eigen::Matrix2f S = P[static_cast<std::size_t>(from)] + kNoise * kNoise * Eigen::Matrix2f::Identity();
    const Eigen::Matrix2f Lc = S.llt().matrixL();
    std::normal_distribution<float> N01(0.0f, 1.0f);
    std::vector<long> cnt(x.size() + 1, 0);   // last = unassigned
    for (long t = 0; t < n; ++t)
    {
        rc::DetectionView d;
        d.xy = x[static_cast<std::size_t>(from)] + Lc * Eigen::Vector2f(N01(rng), N01(rng));
        d.birthable = false;
        const auto res = trk.update(tracks, {d}, true);
        ++cnt[res.assignment[0] >= 0 ? static_cast<std::size_t>(res.assignment[0]) : x.size()];
    }
    return cnt;
}

struct Node
{
    Eigen::Vector2f x;
    Eigen::Matrix2f P;
    double L = 0.0;
    int prev = 0;
    std::map<int, ex::ViewDetect> cells;
};

struct Frame { double pd, pf, m, pd_pred; int cell; };

// The agent's per-frame look for every node (countable_existence.cpp): P_D over the pose belief with this class's OTHER nodes as
// occluders, p_f, the view cell, the cell's predictive; then the association shares and each node's leak and own share.
std::vector<Frame> frame_geometry(const pmb::Rates& r, const pmb::View& v0, double av, const std::vector<Eigen::Vector2f>& poly,
                                  const std::vector<Node>& nodes)
{
    std::vector<Frame> f(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i)
    {
        pmb::View v = v0;
        for (std::size_t k = 0; k < nodes.size(); ++k)
            if (k != i)
            {
                const Eigen::Vector2f c = nodes[k].x, hw{0.5f * kChair.w, 0.5f * kChair.h};
                v.occluders.push_back({{Eigen::Vector2f{c.x() - hw.x(), c.y() - hw.y()}, {c.x() + hw.x(), c.y() - hw.y()},
                                        {c.x() + hw.x(), c.y() + hw.y()}, {c.x() - hw.x(), c.y() + hw.y()}}, kChair.z0, kChair.z1});
            }
        f[i].pd = pmb::P_D_marginal(r, v, kChair, poly, nodes[i].x, nodes[i].P);
        f[i].pf = ex::p_false(r.lambda_fa, av, nodes[i].P + kNoise * kNoise * Eigen::Matrix2f::Identity(), kGate);
        f[i].cell = ex::view_cell(v.cam, nodes[i].x, r.pd);
        f[i].m = ex::cell_reference_pd(r.pd, f[i].cell);
        const auto it = nodes[i].cells.find(f[i].cell);
        f[i].pd_pred = f[i].pd > 0.0 ? ex::cell_p_detect(f[i].pd, f[i].m, it != nodes[i].cells.end() ? &it->second : nullptr) : 0.0;
    }
    return f;
}

struct Assoc { double own; ex::Chain absent; };
std::vector<Assoc> associated(const std::vector<Node>& nodes, const std::vector<Frame>& f, double rho)
{
    std::vector<ex::AssocNode> an;
    for (const auto& n : nodes) an.push_back({n.x, n.P + kNoise * kNoise * Eigen::Matrix2f::Identity()});
    const auto share = ex::association_shares(an, kGate);
    std::vector<double> emission(nodes.size());
    for (std::size_t j = 0; j < nodes.size(); ++j) emission[j] = sig(nodes[j].L) * f[j].pd_pred;   // snapshot: before any update
    std::vector<Assoc> out(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i)
        out[i] = {share[i][i], ex::absent_chain(f[i].pf, rho, ex::neighbour_leak(share, emission, static_cast<int>(i), rho))};
    return out;
}

// One look's log LR for node i without changing its history (a copy of the cell) — what the model predicts each outcome is worth.
double lr_of(const Node& n, const Frame& f, const Assoc& a, bool hit, double rho)
{
    ex::ViewDetect vd{};
    if (const auto it = n.cells.find(f.cell); it != n.cells.end()) vd = it->second;
    return ex::look_log_lr_assoc(hit, f.pd, f.m, a.own, a.absent, n.prev, rho, vd);
}
double p_given(double q, int prev, double rho) { return prev > 0 ? q + rho * (1.0 - q) : prev < 0 ? q * (1.0 - rho) : q; }

struct Scene
{
    pmb::Rates r;
    double acf_dt = 0.0;
    std::vector<Eigen::Vector2f> poly{{0.0f, 0.0f}, {8.0f, 0.0f}, {8.0f, 8.0f}, {0.0f, 8.0f}};
    pmb::UndetectedGrid grid;
    double h = 0.0;
};

// One run: nodes[0..] with truth[k] (does the object exist), looked at from v for n frames. The truth's detector is the model's chain
// (stationary = the table P_D at the node, lag correlation rho = the detector's ACF); a detected object's mask centroid ~ N(x̂, P + R²I); clutter hits a
// node with its p_f (independent of everything else); association by the agent's tracker. Returns, per node, Σ ΔL and
// Σ (ΔL − E[ΔL | ¬E, history]) (the latter meaningful for the nodes that do not exist).
struct RunOut { std::vector<double> dL, resid; std::vector<long> hits; };
RunOut run(const Scene& s, const pmb::View& v, std::vector<Node> nodes, const std::vector<bool>& truth, int n, double rho,
           std::mt19937_64& rng)
{
    rc::InstanceTracker trk;
    trk.set_params(tracker_params());
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::normal_distribution<float> N01(0.0f, 1.0f);
    const double av = s.grid.view_area(v);
    RunOut o{std::vector<double>(nodes.size(), 0.0), std::vector<double>(nodes.size(), 0.0), std::vector<long>(nodes.size(), 0)};
    std::vector<int> det_prev(nodes.size(), 0);
    std::vector<rc::TrackView> tracks(nodes.size());
    for (int t = 0; t < n; ++t)
    {
        const auto f = frame_geometry(s.r, v, av, s.poly, nodes);
        const auto a = associated(nodes, f, rho);
        // the world: masks of the objects that exist
        std::vector<rc::DetectionView> dets;
        for (std::size_t k = 0; k < nodes.size(); ++k)
        {
            if (not truth[k] or not (f[k].pd > 0.0)) { det_prev[k] = 0; continue; }
            const bool det = U(rng) < p_given(f[k].pd, det_prev[k], rho);
            det_prev[k] = det ? 1 : -1;
            if (not det) continue;
            const Eigen::Matrix2f Lc = (nodes[k].P + kNoise * kNoise * Eigen::Matrix2f::Identity()).llt().matrixL();
            rc::DetectionView d;
            d.xy = nodes[k].x + Lc * Eigen::Vector2f(N01(rng), N01(rng));
            d.birthable = false;
            dets.push_back(d);
        }
        for (std::size_t k = 0; k < nodes.size(); ++k)
        { tracks[k].id = k + 1; tracks[k].xy = nodes[k].x; tracks[k].cov = nodes[k].P; tracks[k].has_cov = true; }
        const auto res = trk.update(tracks, dets, true);
        std::vector<bool> hit(nodes.size(), false);
        for (std::size_t d = 0; d < dets.size(); ++d) if (res.assignment[d] >= 0) hit[static_cast<std::size_t>(res.assignment[d])] = true;
        for (std::size_t k = 0; k < nodes.size(); ++k) if (f[k].pd > 0.0 and U(rng) < f[k].pf) hit[k] = true;   // clutter in the gate
        // the model's update of every node (predict, then the look)
        for (std::size_t k = 0; k < nodes.size(); ++k)
        {
            Node& nd = nodes[k];
            const double L0 = nd.L;
            const double Lp = t == 0 ? L0 : ex::predict(L0, s.h, kDt);
            double expect = Lp - L0;
            if (f[k].pd > 0.0)
            {   // E[ΔL | ¬E, history]: the outcome's ¬E chain, at the associated p_f (the leak included)
                const double q0 = p_given(a[k].absent.q, nd.prev, a[k].absent.rho);
                expect += q0 * lr_of(nd, f[k], a[k], true, rho) + (1.0 - q0) * lr_of(nd, f[k], a[k], false, rho);
            }
            double L = Lp;
            if (f[k].pd > 0.0)
            {
                auto& vd = nd.cells.try_emplace(f[k].cell, ex::ViewDetect{}).first->second;
                L += ex::look_log_lr_assoc(hit[k], f[k].pd, f[k].m, a[k].own, a[k].absent, nd.prev, rho, vd);
            }
            nd.prev = ex::next_run(hit[k], f[k].pd);
            nd.L = L;
            o.dL[k] += L - L0;
            o.resid[k] += (L - L0) - expect;
            o.hits[k] += hit[k] ? 1 : 0;
        }
    }
    return o;
}

struct MeanCI { double mean, half; };
MeanCI mean_ci(const std::vector<double>& v)
{
    double m = 0.0; for (double x : v) m += x; m /= double(v.size());
    double s2 = 0.0; for (double x : v) s2 += (x - m) * (x - m); s2 /= double(v.size() - 1);
    return {m, kZ * std::sqrt(s2 / double(v.size()))};
}
}  // namespace

int main()
{
    std::setlocale(LC_ALL, "");
    Scene s;
    {
        const auto t = rc::capture::detection_table_or_generic(REPO_DIR "/common/concept_manifest/mask_pd_by_visibility.csv", "chair");
        CHECK(t.has_value());
        if (not t) return 1;
        s.r.pd = *t; s.r.lambda_fa = t->clutter_rate;
        const auto a = rc::capture::load_look_acf(REPO_DIR "/common/concept_manifest/mask_acf_by_time.csv", "chair", kDt);
        CHECK(a.has_value());
        if (not a) return 1;
        s.acf_dt = a->acf(kDt);
        s.h = ex::hazard_per_s(3.0, 0.30, std::min(kChair.w, kChair.h));   // chair [prior.permanence] (3 moves/day, 0.30 m)
        s.grid.set_polygon(s.poly, std::min(kChair.w, kChair.h), ex::kViewRes);
    }
    std::mt19937_64 rng(20261210);
    const Eigen::Matrix2f Pfit = 0.05f * 0.05f * Eigen::Matrix2f::Identity();   // a fitted chair (σ 5 cm)
    const Eigen::Vector2f xj{4.0f, 4.0f};

    // ── (1) the association share against the tracker ──────────────────────────────────────────────────────────────
    {
        struct Case { const char* what; Eigen::Vector2f xi; Eigen::Matrix2f Pi; };
        const Case cases[] = {{"equal σ, 0.5 m", {4.5f, 4.0f}, Pfit},
                              {"wide duplicate σ 0.25 m, 0.4 m", {4.4f, 4.0f}, 0.25f * 0.25f * Eigen::Matrix2f::Identity()},
                              {"equal σ, 0.8 m", {4.8f, 4.0f}, Pfit}};
        constexpr long kN = 40000;
        for (const auto& c : cases)
        {
            const std::vector<Eigen::Vector2f> x{xj, c.xi};
            const std::vector<Eigen::Matrix2f> P{Pfit, c.Pi};
            const auto share = ex::association_shares({{x[0], P[0] + kNoise * kNoise * Eigen::Matrix2f::Identity()},
                                                       {x[1], P[1] + kNoise * kNoise * Eigen::Matrix2f::Identity()}}, kGate);
            for (int from = 0; from < 2; ++from)
            {
                const auto cnt = tracker_counts(x, P, from, kN, rng);
                for (int to = 0; to < 2; ++to)
                {
                    const auto wi = wilson(cnt[static_cast<std::size_t>(to)], kN, kZ);
                    const double m = share[static_cast<std::size_t>(from)][static_cast<std::size_t>(to)];
                    std::printf("(1) %-30s mask of %s -> %s: model %.4f, tracker %.4f [%.4f, %.4f]\n", c.what, from ? "dup " : "real",
                                to ? "dup " : "real", m, double(cnt[static_cast<std::size_t>(to)]) / kN, wi.lo, wi.hi);
                    CHECK(m >= wi.lo and m <= wi.hi);
                }
            }
        }
        // an isolated node: its own mask is associated iff it falls inside its own χ² gate — 1 − e^(−γ/2), no neighbour to lose it to
        const auto one = ex::association_shares({{xj, Pfit + kNoise * kNoise * Eigen::Matrix2f::Identity()}}, kGate);
        std::printf("(1) isolated: own share %.6f (closed form %.6f)\n", one[0][0], -std::expm1(-0.5 * kGate));
        CHECK(std::abs(one[0][0] + std::expm1(-0.5 * kGate)) <= 1e-9);
    }

    // both in full view, side by side across the line of sight (neither hides the other), 2 m in front of the camera
    pmb::View v;
    v.cam = {4.25f, 2.0f}; v.heading = static_cast<float>(M_PI / 2); v.hfov = 1.92f;

    // ── (2) the duplicate loses existence; the real chair is confirmed ──────────────────────────────────────────────
    {
        constexpr int kRuns = 200, kFrames = 600;
        std::vector<double> dLi, dLj;
        long hi = 0, looks = 0;
        for (int k = 0; k < kRuns; ++k)
        {
            std::vector<Node> nodes(2);
            nodes[0].x = xj; nodes[0].P = Pfit; nodes[0].L = 5.0;
            nodes[1].x = {4.5f, 4.0f}; nodes[1].P = Pfit; nodes[1].L = 5.0;
            const auto o = run(s, v, nodes, {true, false}, kFrames, s.acf_dt, rng);
            dLj.push_back(o.dL[0]); dLi.push_back(o.dL[1]);
            hi += o.hits[1]; looks += kFrames;
        }
        const auto mi = mean_ci(dLi), mj = mean_ci(dLj);
        std::printf("(2) 60 s in view, ρ %.3f: duplicate hit rate %.4f, ΔL %.2f ± %.2f | real ΔL %.2f ± %.2f\n", s.acf_dt,
                    double(hi) / looks, mi.mean, mi.half, mj.mean, mj.half);
        CHECK(mi.mean + mi.half < 0.0);   // the duplicate's existence falls
        CHECK(mj.mean - mj.half > 0.0);   // the real chair's rises
    }

    // ── (3) the predicted rate: E[ΔL − E_model[ΔL | ¬E]] = 0 for a phantom ────────────────────────────────────────────
    {
        constexpr int kRuns = 200, kFrames = 300;
        std::vector<double> ri, rc0, dLi, dLc;
        for (int k = 0; k < kRuns; ++k)
        {
            std::vector<Node> pair(2);
            pair[0].x = xj; pair[0].P = Pfit; pair[0].L = 5.0;
            pair[1].x = {4.5f, 4.0f}; pair[1].P = Pfit; pair[1].L = 5.0;
            const auto o = run(s, v, pair, {true, false}, kFrames, 0.0, rng);
            ri.push_back(o.resid[1]); dLi.push_back(o.dL[1]);
            std::vector<Node> lone(1);
            lone[0].x = {4.5f, 4.0f}; lone[0].P = Pfit; lone[0].L = 5.0;
            const auto c = run(s, v, lone, {false}, kFrames, 0.0, rng);
            rc0.push_back(c.resid[0]); dLc.push_back(c.dL[0]);
        }
        const auto a = mean_ci(ri), b = mean_ci(rc0), da = mean_ci(dLi), db = mean_ci(dLc);
        std::printf("(3) 30 s, ρ 0: duplicate ΔL %.2f, Σ(ΔL − predicted) %.3f ± %.3f | isolated phantom ΔL %.2f, Σ(ΔL − predicted) %.3f ± %.3f\n",
                    da.mean, a.mean, a.half, db.mean, b.mean, b.half);
        CHECK(std::abs(a.mean) <= a.half);
        CHECK(std::abs(b.mean) <= b.half);
        CHECK(da.mean < 0.0 and db.mean < 0.0);
    }

    std::printf(bad ? "phantom_association_test: %d FAILED\n" : "phantom_association_test: all passed\n", bad);
    return bad ? 1 : 0;
}
