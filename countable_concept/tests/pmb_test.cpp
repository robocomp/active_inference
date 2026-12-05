// pmb_test — PMB1 (Fable Q9 steps 1–4; review fix round 1): existence with undetected objects, on synthetic rooms whose truth is
// drawn from distributions the model was NOT told. The model is countable_pmb.h, the header the agent runs, with the agent's own data
// (common/concept_manifest/mask_pd_by_visibility.csv). Association to nodes is the real rc::InstanceTracker (births held, as in the
// agent's pmb mode); node removal is the existing rc::exist::decide_removal.
//
// What the model is told: λ_new = 0.10 objects per visit (LinkLambdaNew), FD1's λ_fa, the measured P_D-by-visibility table and its
// within-cell ρ, the class prior box, the room outline and the known furniture. The WORLDS (rooms: a 6 × 5 m rectangle and an L of
// the same bounding box, half each, two known pieces of furniture per room that block the line of sight):
//   specified   objects ~ Poisson(λ_new) per visit, uniform; clutter ~ Poisson(λ_fa) per frame over the area in view; P_D = the table;
//               detection a two-state Markov chain at the class's measured ρ (the sensor round 3 measured); mask noise =
//               DetectionNoiseM (the model's R)                                                       ← ASSERTED (Wilson 99.9 %)
//   independent detection i.i.d. per frame (the model assumes the measured ρ)
//   density×30  3 objects per visit
//   false×2/×½  clutter at 2 λ_fa / λ_fa / 2
//   size±40%    each true box scaled U(0.6, 1.4) per axis (the model predicts visibility with the prior box)
//   unseen      objects only in the leg of the L the robot never looks into
//   persistent  clutter does not fall uniformly: three fixed "confusable" spots per room each emit a persistent Markov false mask
//               (lag-1 ρ as above), total rate λ_fa (FD1: table masks on nightstands, near-field bed masks)
//
//   (1) reliability of r at stopping times (creation; promotion or end of visit), labelled by the origin of the creating mask
//   (2) churn vs BASE (BirthFrames 8 on the real tracker, classic 0.20 m candidate match as the agent configures it) and vs BM1, in a
//       stop-and-look room with the MEASURED mask error (σ = range · σ_px / f, FD1/step0, AR(1) frame to frame at the class ρ)
//   (3) birth latency, first frame in view → node, same world
//   (4) a room looked at with nothing in it: the undetected mass falls; a place behind furniture keeps it
//   (5) a grown outline: the new area takes the arrival density
//
// Run: ./pmb_test [--quick]   (ctest: --quick = 300 specified visits per class; the full run adds the misspecified worlds)
// Diagnostic environment (A/B only, never set by ctest): PMB_ONLY=<class>, PMB_EPS=<visits>, PMB_LABEL=origin (the round 1–3 truth
// label), PMB_NO_RECYCLE, PMB_RES=<grid divisor>, PMB_RECT_ONLY, PMB_NO_FURN.
#include "countable_pmb.h"
#include "../../common/instance_tracker/instance_tracker.h"
#include "../../common/existence_belief/existence_belief.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#ifndef REPO_DIR
#define REPO_DIR "../.."
#endif

namespace pmb = rc::countable::pmb;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// The seven classes as the agent reads them: FD1's λ_fa; the class prior box, GateFallbackM, DetectionNoiseM, BirthMinSepM from
// each class config; σ_px (FD1 / 2026-11-24-step0, the mask boundary error) for the measured mask noise of (2)–(3).
struct Cls { const char* name; float pfa; float w, h, z0, z1; float gate_m, noise_m, min_sep; float sigma_px; };
static const Cls kClasses[] = {
    {"chair",        0.0429f, 0.50f, 0.465f, 0.0f, 0.905f, 0.40f, 0.20f, 0.70f, 4.51f},
    {"table",        0.1464f, 1.448f, 1.448f, 0.0f, 0.572f, 0.50f, 0.35f, 0.60f, 63.09f},
    {"refrigerator", 0.0021f, 0.60f, 0.60f, 0.0f, 1.90f, 0.50f, 0.35f, 0.60f, 4.51f},
    {"hood",         0.0052f, 0.90f, 0.50f, 1.55f, 2.05f, 0.50f, 0.35f, 0.60f, 4.51f},
    {"nightstand",   0.0150f, 0.51f, 0.51f, 0.0f, 0.62f, 0.50f, 0.35f, 0.40f, 8.56f},
    {"bed",          0.0812f, 1.75f, 2.10f, 0.0f, 0.65f, 1.00f, 0.60f, 1.20f, 24.11f},
    {"toilet",       0.0010f, 0.58f, 0.73f, 0.0f, 0.90f, 0.50f, 0.35f, 0.50f, 13.05f}};
static constexpr float kLambda = 0.10f;   // Tracker.LinkLambdaNew (a GUESS, flagged in the loader)
static constexpr float kFocal = 448.1f;   // ZED focal (px), FD1
static constexpr float kDt = 0.1f;        // the synthetic world's frame period (s): 10 Hz, NOT the dumps' 159 ms — ρ goes through elapsed time
// The persistent confuser of the persistent worlds: a known object of another class read as this one at the rate and persistence
// FD1/round 3 measured for the strongest confusion, table masks on nightstands (197/599 → 0.33 per eligible pair, lag-1 ρ 0.81).
static constexpr float kConfP = 0.33f, kConfRho = 0.81f;

enum class World { Specified, Density, False2, FalseHalf, Size, Unseen, Independent, Persistent, PersistentKnown };
static const char* wname(World w)
{
    switch (w) { case World::Specified: return "specified"; case World::Density: return "density x30"; case World::False2: return "false x2";
                 case World::FalseHalf: return "false x1/2"; case World::Size: return "size +-40%"; case World::Unseen: return "unseen";
                 case World::Independent: return "independent frames"; case World::Persistent: return "persistent, confuser unknown";
                 case World::PersistentKnown: return "persistent, confuser known"; }
    return "?";
}

static const std::vector<Eigen::Vector2f> kRect = {{0, 0}, {6, 0}, {6, 5}, {0, 5}};
// The L: the rectangle minus its upper-right 3 × 2.5 m. From the lower-left the inner corner (3, 2.5) and the walls hide the far leg.
static const std::vector<Eigen::Vector2f> kL = {{0, 0}, {6, 0}, {6, 2.5f}, {3, 2.5f}, {3, 5}, {0, 5}};

struct Bins
{
    static constexpr int NB = 10;
    double sp[NB] = {}, st[NB] = {}; long n[NB] = {}, ns[NB] = {}; long last[NB];
    Bins() { std::fill(last, last + NB, -1L); }
    void add(float p, bool truth, long hyp)
    {
        const int k = std::min(NB - 1, static_cast<int>(p * NB));
        sp[k] += p; st[k] += truth; ++n[k];
        if (last[k] != hyp) { last[k] = hyp; ++ns[k]; }
    }
    int print(const char* tag, bool assert_it, std::vector<int>* failed_bins = nullptr) const
    {
        int fails = 0; double ece = 0; long N = 0;
        for (int k = 0; k < NB; ++k) N += n[k];
        std::printf("    %-32s", tag);
        for (int k = 0; k < NB; ++k)
        {
            if (n[k] == 0) { std::printf("   -     "); continue; }
            const double pm = sp[k] / n[k], fe = st[k] / n[k];
            ece += std::abs(pm - fe) * n[k] / std::max(1L, N);
            const double z = 3.29, nn = static_cast<double>(ns[k]);
            const double cen = (fe + z * z / (2 * nn)) / (1 + z * z / nn);
            const double half = z * std::sqrt(fe * (1 - fe) / nn + z * z / (4 * nn * nn)) / (1 + z * z / nn);
            const bool ok = pm >= cen - half - 1e-3 and pm <= cen + half + 1e-3;
            if (not ok) { ++fails; if (failed_bins) failed_bins->push_back(k); }
            std::printf(" %.2f/%.2f%s", pm, fe, ok ? " " : "*");
        }
        std::printf("  ECE %.3f%s\n", ece, assert_it ? (fails ? "  ← FAIL" : "  (asserted)") : "");
        return fails;
    }
};
struct Cal { Bins created, final_; };

struct Obj { Eigen::Vector2f xy; pmb::ClassBox box; int first_view = -1; int born = -1; int prev = 0; Eigen::Vector2f off{0, 0}; bool has_node = false; };
struct Node { std::uint64_t id; Eigen::Vector2f xy; int origin; rc::exist::ExistenceBelief b; rc::exist::RemovalDebounce db; };
struct Episode { int created = 0, created_true = 0, removed = 0; std::vector<int> latency; float lam_before = 0, lam_after = 0, lam_hidden = -1; };

enum class Arm { PMB, BASE, BM1 };

struct RunOpts
{
    World world = World::Specified;
    Arm arm = Arm::PMB;
    int T = 240;
    int fixed_objects = -1;     // ≥ 0: exactly this many objects
    bool live_like = false;     // (2)–(3): stop-and-look robot, measured mask error, rectangle room, no furniture
    bool empty_room = false;    // (4)
};

static Episode run(const Cls& c, const pmb::DetectionTable& table, const rc::capture::LookAcf& acf, const RunOpts& o, std::mt19937& rng,
                   Cal* cal, long& hyp_base)
{
    std::uniform_real_distribution<float> U(0.f, 1.f);
    std::normal_distribution<float> N01(0.f, 1.f);
    const bool L = not o.live_like and not o.empty_room and std::getenv("PMB_RECT_ONLY") == nullptr and (o.world == World::Unseen or U(rng) < 0.5f);
    const auto& poly = L ? kL : kRect;
    const auto in_room = [&](const Eigen::Vector2f& p) { return pmb::inside(poly, p); };
    const pmb::ClassBox box{c.w, c.h, c.z0, c.z1};
    pmb::Rates rates; rates.pd = table; rates.lambda_fa = table.clutter_rate; rates.lambda_new = kLambda;
    rates.acf = &acf;
    rates.rho = acf.valid() ? float(acf(kDt)) : 0.0f;   // the class's MEASURED ACF at the world's 10 Hz (ET1's LookAcf): model and world alike
    const float lam = table.clutter_rate;
    const float fa_true = o.world == World::False2 ? 2.f * lam : o.world == World::FalseHalf ? 0.5f * lam : lam;
    const float rho = rates.rho;
    const float rho_conf = rates.conf_rho(kConfRho, kDt);
    const bool persistent = o.world == World::Persistent or o.world == World::PersistentKnown;
    const bool corr_det = o.world != World::Independent;   // the measured sensor: a Markov detector at the class ρ

    pmb::View v;
    v.hfov = 2.0f * std::atan(640.f / kFocal);
    // two known pieces of furniture (0.8 × 0.6 m, height unknown ⇒ every band) at random interior places — for the world AND the model
    if (not o.live_like and std::getenv("PMB_NO_FURN") == nullptr)
        for (int k = 0; k < 2; ++k)
        {
            const Eigen::Vector2f ctr{0.8f + 4.4f * U(rng), 0.8f + 3.4f * U(rng)};
            if (not in_room(ctr)) continue;
            v.occluders.push_back({{Eigen::Vector2f(ctr.x() - 0.4f, ctr.y() - 0.3f), Eigen::Vector2f(ctr.x() + 0.4f, ctr.y() - 0.3f),
                                    Eigen::Vector2f(ctr.x() + 0.4f, ctr.y() + 0.3f), Eigen::Vector2f(ctr.x() - 0.4f, ctr.y() + 0.3f)}, 0.f, 0.f});
        }
    const auto inside_furniture = [&](const Eigen::Vector2f& p)
    { return std::ranges::any_of(v.occluders, [&](const pmb::Occluder& oc) { return pmb::inside(oc.corners, p); }); };

    Eigen::Vector2f rob;
    int rt = 0;
    do { rob = L ? Eigen::Vector2f(0.5f + 2.0f * U(rng), 0.5f + 1.5f * U(rng)) : Eigen::Vector2f(1.f + 4.f * U(rng), 1.f + 3.f * U(rng)); }
    while (inside_furniture(rob) and ++rt < 100);
    if (o.live_like) rob = {3.f, 2.5f};

    std::vector<Obj> objs;
    int n_obj = o.fixed_objects >= 0 ? o.fixed_objects : (o.world == World::Density ? 3 : o.world == World::Unseen ? 2 : -1);
    if (n_obj < 0) { std::poisson_distribution<int> P(kLambda); n_obj = P(rng); }
    if (o.empty_room) n_obj = 0;
    for (int i = 0; i < n_obj; ++i)
    {
        Obj ob;
        int tries = 0;
        do {
            ob.xy = o.world == World::Unseen ? Eigen::Vector2f(0.2f + 2.6f * U(rng), 3.0f + 1.9f * U(rng))   // the L's far leg
                                             : Eigen::Vector2f(6.f * U(rng), 5.f * U(rng));
        } while ((not in_room(ob.xy) or inside_furniture(ob.xy)) and ++tries < 100);
        ob.box = box;
        if (o.world == World::Size) { ob.box.w *= 0.6f + 0.8f * U(rng); ob.box.h *= 0.6f + 0.8f * U(rng); }
        objs.push_back(ob);
    }
    std::vector<Eigen::Vector2f> spots; std::vector<char> spot_on;
    if (persistent)
        for (int k = 0; k < 3; ++k)
        {
            Eigen::Vector2f p; int tries = 0;
            do p = {6.f * U(rng), 5.f * U(rng)}; while (not in_room(p) and ++tries < 100);
            spots.push_back(p); spot_on.push_back(0);
        }

    pmb::UndetectedGrid grid;
    grid.set_polygon(poly, std::min(c.w, c.h), std::getenv("PMB_RES") ? std::atoi(std::getenv("PMB_RES")) : pmb::kRes);   // diagnostic A/B only
    grid.arrive(kLambda);
    pmb::CandidateStore store;
    store.set_recycling(std::getenv("PMB_NO_RECYCLE") == nullptr);   // diagnostic A/B only
    rc::InstanceTracker tr;
    rc::TrackerParams tp; tp.gate_fallback_m = c.gate_m; tp.detection_noise_m = c.noise_m; tp.birth_min_sep_m = c.min_sep;
    tp.birth_frames = 8.0f; tp.death_frames = 1 << 30; tp.multi_det_per_track = true;
    tr.set_params(tp);
    rc::exist::RemovalPolicy pol; pol.logodds_max = 4.0f; pol.removal_prob = 0.12f; pol.remove_frames = 15.0f;

    std::vector<Node> nodes; std::uint64_t next_node = 1;
    std::map<std::uint64_t, std::map<int, int>> hits_of;   // per candidate: masks taken, by origin (object index, −1 clutter)
    std::map<std::uint64_t, int> first_origin;
    const bool origin_labels = std::getenv("PMB_LABEL") and std::strcmp(std::getenv("PMB_LABEL"), "origin") == 0;
    Episode ep;
    ep.lam_before = grid.total();
    const float var = c.noise_m * c.noise_m;
    std::vector<int> spot_prev;
    for (int t = 0; t < o.T; ++t)
    {
        if (o.live_like)
        {   // stop-and-look: 3 s still, then a 60° turn over 1 s
            const int ph = t % 40, seg = t / 40;
            v.heading = seg * static_cast<float>(M_PI) / 3.f + (ph >= 30 ? (ph - 30) / 10.f * static_cast<float>(M_PI) / 3.f : 0.f);
        }
        else if (o.world == World::Unseen) v.heading = -0.3f + 0.8f * std::sin(2.f * static_cast<float>(M_PI) * t / 240.f);   // never up the leg
        else v.heading = 2.f * static_cast<float>(M_PI) * t / 240.f;
        v.cam = rob;
        std::vector<rc::DetectionView> dets; std::vector<int> origin;
        for (int i = 0; i < static_cast<int>(objs.size()); ++i)
        {
            auto& ob = objs[i];
            const float pd = pmb::P_D(rates, v, ob.box, poly, ob.xy);
            if (pd > 0.f and ob.first_view < 0) ob.first_view = t;
            // the sensor's two-state chain WITHIN a look: the first in-view frame detects at P_D, the next ones at the conditional
            const bool det = pd > 0.f and U(rng) < (corr_det ? pmb::p_det_given(pd, ob.prev, rho) : pd);
            ob.prev = pd > 0.f ? (det ? 1 : -1) : 0;
            if (not det) continue;
            Eigen::Vector2f z;
            if (o.live_like)
            {   // the MEASURED mask error: σ = range · σ_px / f, AR(1) at ρ frame to frame (a view repeats its error)
                const float sd = (ob.xy - v.cam).norm() * c.sigma_px / kFocal;
                ob.off = rho * ob.off + std::sqrt(1.f - rho * rho) * sd * Eigen::Vector2f(N01(rng), N01(rng));
                z = ob.xy + ob.off;
            }
            else z = ob.xy + c.noise_m * Eigen::Vector2f(N01(rng), N01(rng));
            rc::DetectionView d; d.xy = z; d.slice_index = static_cast<int>(dets.size()); dets.push_back(d); origin.push_back(i);
        }
        if (persistent)
        {   // three confusable objects (0.5 × 0.5 m, 0.6 m tall) of another class, each read as this class at kConfP, persistent at kConfRho,
            // plus the residual clutter
            for (std::size_t k = 0; k < spots.size(); ++k)
            {
                if (spot_prev.size() < spots.size()) spot_prev.assign(spots.size(), 0);
                const bool vis = pmb::visibility(v, pmb::ClassBox{0.5f, 0.5f, 0.0f, 0.6f}, poly, spots[k]).has_value();
                const bool on = vis and U(rng) < pmb::p_det_given(kConfP, spot_prev[k], rho_conf);
                spot_prev[k] = vis ? (on ? 1 : -1) : 0;
                spot_on[k] = on ? 1 : 0;
                if (not on) continue;
                rc::DetectionView d; d.xy = spots[k] + 0.05f * Eigen::Vector2f(N01(rng), N01(rng)); d.slice_index = static_cast<int>(dets.size());
                dets.push_back(d); origin.push_back(-1);
            }
        }
        {
            std::poisson_distribution<int> Pc(fa_true);
            for (int k = Pc(rng), tries = 0; k > 0 and tries < 400; ++tries)
            {
                const Eigen::Vector2f x{6.f * U(rng), 5.f * U(rng)};
                if (not in_room(x) or not pmb::in_view(v, poly, x)) continue;
                rc::DetectionView d; d.xy = x; d.slice_index = static_cast<int>(dets.size()); dets.push_back(d); origin.push_back(-1); --k;
            }
        }
        std::vector<rc::TrackView> tracks;
        for (const auto& n : nodes)
        { rc::TrackView tv; tv.id = n.id; tv.xy = n.xy; tv.cov = var * Eigen::Matrix2f::Identity(); tv.has_cov = true; tracks.push_back(tv); }
        const auto res = tr.update(tracks, dets, o.arm != Arm::BASE);

        // node existence (test-only, not the agent's channels — review M5): the PMB hit/miss on the node's place, then the existing rule
        const float A = grid.view_area(v), kappa = A > 0.f ? rates.lambda_fa / A : 0.f;
        std::vector<int> hit(nodes.size(), -1);
        for (std::size_t d = 0; d < dets.size(); ++d) if (res.assignment[d] >= 0 and hit[res.assignment[d]] < 0) hit[res.assignment[d]] = static_cast<int>(d);
        std::vector<std::uint64_t> doomed;
        for (std::size_t k = 0; k < nodes.size(); ++k)
        {
            auto& n = nodes[k];
            const float pd = pmb::P_D(rates, v, box, poly, n.xy);
            if (kappa > 0.f)
            {
                if (hit[k] >= 0)
                {
                    const Eigen::Vector2f e = dets[hit[k]].xy - n.xy;
                    n.b.integrate(1.f, std::log(1.f + pd * (pmb::gauss2(e, 2.f * var * Eigen::Matrix2f::Identity()) / kappa - 1.f)));   // = M1
                }
                else if (pd > 0.f) n.b.integrate(1.f, std::log(1.f - pd));
            }
            if (rc::exist::decide_removal(n.b, n.db, pol, pd).remove) doomed.push_back(n.id);
        }
        for (const auto id : doomed)
        {   // a removed node no longer represents its object: a later hypothesis for that object is true again; its mass returns (N5)
            for (const auto& n : nodes)
                if (n.id == id)
                {
                    if (n.origin >= 0) objs[n.origin].has_node = false;
                    if (o.arm == Arm::PMB and std::getenv("PMB_NO_RETURN") == nullptr) grid.add_mass(n.xy, var * Eigen::Matrix2f::Identity(), n.b.p_exists());
                }
            std::erase_if(nodes, [&](const Node& n) { return n.id == id; }); ++ep.removed;
        }

        const auto make_node = [&](const Eigen::Vector2f& xy, int org, float r)
        {
            if (org >= 0 and objs[org].has_node) org = -1;   // a second node for an object that has one: a duplicate
            nodes.push_back({next_node++, xy, org, rc::exist::ExistenceBelief(std::clamp(std::log(r / (1.f - r)), -4.f, 4.f), 4.f), {}});
            ++ep.created;
            if (org >= 0) { ++ep.created_true; objs[org].has_node = true; if (objs[org].born < 0) objs[org].born = t; }
        };
        if (o.arm == Arm::BASE) { for (const int d : res.births) make_node(dets[d].xy, origin[d], 0.5f); continue; }

        std::vector<pmb::Det> pd; std::vector<int> det_of;
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
        {
            if (res.assignment[d] >= 0) continue;
            if (o.arm == Arm::BM1 and std::ranges::any_of(nodes, [&](const Node& n) { return (n.xy - dets[d].xy).norm() < c.min_sep; })) continue;   // pmb: none (M6)
            pd.push_back({dets[d].xy, var, 1.0f, d}); det_of.push_back(d);
        }
        if (o.arm == Arm::BM1)
        {   // BM1: a node per unexplained mask at σ(logit λ + log(p_d/p_fa)), p_d the FD1 pooled order 0.75
            const float Lb = std::clamp(std::log(kLambda / (1.f - kLambda)) + std::log(0.75f / c.pfa), -4.f, 4.f);   // BM1 used FD1's total rate
            for (std::size_t k = 0; k < pd.size(); ++k) make_node(pd[k].xy, origin[det_of[k]], 1.f / (1.f + std::exp(-Lb)));
            continue;
        }
        std::vector<pmb::Known> known;
        for (const auto& n : nodes) known.push_back({n.xy, var * Eigen::Matrix2f::Identity(), n.b.p_exists()});
        std::vector<pmb::Confuser> confusers;
        if (o.world == World::PersistentKnown)
            for (std::size_t k = 0; k < spots.size(); ++k)
                confusers.push_back({k + 1, spots[k], (0.25f / 12.0f) * Eigen::Matrix2f::Identity(), 0.5f, 0.5f, 0.0f, 0.6f, kConfP, kConfRho});
        const auto sr = store.step(pd, grid, v, box, rates, 9.0f, known, confusers, kDt);
        // TRUTH LABEL (review fix round 1): a Bernoulli stands for the object whose masks it has taken MOST of — its identity follows
        // its data, not its first mask. It is true when that object is real, not already a node, and no other live hypothesis holds
        // more of that object's masks. (PMB_LABEL=origin: the round 1–3 rule, the creating mask only — kept for the A/B.)
        for (std::size_t k = 0; k < pd.size(); ++k)
            if (const auto id = sr.cand_of_det[k]; id != 0) ++hits_of[id][origin[det_of[k]]];
        std::vector<std::uint64_t> live;
        for (const auto& q : store.candidates()) live.push_back(q.id);
        for (const auto& q : sr.promoted) live.push_back(q.cand_id);
        const auto label = [&](std::uint64_t id) -> int
        {
            const auto& h = hits_of[id];
            if (h.empty()) return -1;
            int org = -1, best = -1;
            if (origin_labels) { org = first_origin[id]; best = 1; }
            else for (const auto& [o2, n2] : h) if (n2 > best) { best = n2; org = o2; }
            if (org < 0 or objs[org].has_node) return -1;
            for (const auto q : live)
            {
                if (q == id) continue;
                const auto it = hits_of[q].find(org);
                if (it == hits_of[q].end()) continue;
                const int nq = origin_labels ? (first_origin[q] == org ? 1 : 0) : it->second;
                if (nq > best or (nq == best and nq > 0 and q < id)) return -1;
            }
            return org;
        };
        for (const auto& [id, k] : sr.born)
        {
            first_origin[id] = origin[det_of[k]];
            if (cal)
            {
                float r0 = -1.f;
                for (const auto& q : store.candidates()) if (q.id == id) r0 = q.r();
                for (const auto& q : sr.promoted) if (q.cand_id == id) r0 = q.r;
                if (r0 >= 0.f) cal->created.add(r0, label(id) >= 0, hyp_base + static_cast<long>(id));
            }
        }
        for (const auto& p : sr.promoted)
        {
            const int org = label(p.cand_id);
            if (cal) cal->final_.add(p.r, org >= 0, hyp_base + static_cast<long>(p.cand_id));
            make_node(p.xy, org, p.r);
        }
    }
    if (cal)
    {
        std::vector<std::uint64_t> live;
        for (const auto& q : store.candidates()) live.push_back(q.id);
        for (const auto& k : store.candidates())
        {
            const auto& h = hits_of[k.id];
            int org = -1, best = -1;
            if (origin_labels) { org = first_origin[k.id]; best = 1; }
            else for (const auto& [o2, n2] : h) if (n2 > best) { best = n2; org = o2; }
            bool truth = org >= 0 and not objs[org].has_node;
            for (const auto q : live)
            {
                if (not truth or q == k.id) continue;
                const auto it = hits_of[q].find(org);
                if (it == hits_of[q].end()) continue;
                const int nq = origin_labels ? (first_origin[q] == org ? 1 : 0) : it->second;
                if (nq > best or (nq == best and nq > 0 and q < k.id)) truth = false;
            }
            cal->final_.add(k.r(), truth, hyp_base + static_cast<long>(k.id));
        }
    }
    ep.lam_after = grid.total();
    if (not v.occluders.empty())   // (4): the undetected density just behind the first piece of furniture, seen from the robot
    {
        const auto& oc = v.occluders.front().corners;
        const Eigen::Vector2f ctr = 0.25f * (oc[0] + oc[1] + oc[2] + oc[3]);
        const Eigen::Vector2f behind = ctr + 0.6f * (ctr - rob).normalized();
        ep.lam_hidden = in_room(behind) ? grid.density(behind) : -1.f;
    }
    for (const auto& ob : objs) ep.latency.push_back(ob.first_view < 0 ? -2 : ob.born < 0 ? -1 : ob.born - ob.first_view);
    hyp_base += 10000000;
    return ep;
}

int main(int argc, char** argv)
{
    // --known-failure calibration: the recorded specified-world calibration failure (ctest pmb_calibration_known_failure). Runs ONLY
    // section (1)'s specified world at 1000 visits — the run the rows were recorded from (task-PMB1-report.md, "Merge into
    // shared-engine", 76df54b0 + PMB) — and prints "still failing as recorded" only when EXACTLY these rows fail: a crash, any other
    // failing row, or a fixed row fails the entry. Lifted by the posterior-decision / long-memory task (the first-order chain under
    // the measured long memory is the open suspect); re-record the set there, or remove the entry when the specified world passes.
    const bool known_failure = argc > 2 and std::strcmp(argv[1], "--known-failure") == 0 and std::strcmp(argv[2], "calibration") == 0;
    const bool quick = known_failure or (argc > 1 and std::strcmp(argv[1], "--quick") == 0);
    const int episodes = known_failure ? 1000 : std::getenv("PMB_EPS") ? std::atoi(std::getenv("PMB_EPS")) : (quick ? 300 : 2000);   // PMB_EPS: diagnostic
    std::vector<std::string> failed_rows;   // "<class>:<c|p><bin>" — creation / promoted-or-end
    const std::string csv = std::string(REPO_DIR) + "/common/concept_manifest/mask_pd_by_visibility.csv";
    std::printf("pmb_test — PMB1 existence with undetected objects; truth drawn from distributions the model was not told\n");
    std::printf("(model: λ_new %.2f per visit, FD1 λ_fa, the measured P_D table and ρ from %s; %d visits × 240 frames per world)\n\n",
                kLambda, csv.c_str(), episodes);

    std::vector<pmb::DetectionTable> tables;
    for (const auto& c : kClasses)
    {
        std::string why;
        const auto t = pmb::load_detection_table(csv, c.name, &why);
        if (not t) { std::printf("FAIL: %s\n", why.c_str()); return 1; }
        tables.push_back(*t);
    }
    // the detector's MEASURED ACF per class (ET1: common/concept_manifest/mask_acf_by_time.csv, rc::capture::load_look_acf)
    std::vector<rc::capture::LookAcf> acfs;
    for (const auto& c : kClasses)
    {
        std::string why;
        const auto a = rc::capture::load_look_acf(std::string(REPO_DIR) + "/common/concept_manifest/mask_acf_by_time.csv", c.name, kDt, &why);
        if (not a) { std::printf("FAIL: %s\n", why.c_str()); return 1; }
        acfs.push_back(a->acf);
    }
    // the loader: Jeffreys means, never 1 on a measured cell (review M3)
    CHECK(tables[5](1.0f, 2.5f) < 1.0f and tables[5](1.0f, 2.5f) > 0.98f);   // bed fully in view at 2–3 m: 55/55 → 55.5/56 (never 1)

    std::printf("(1) reliability of r — per bin predicted/empirical (* = outside Wilson 99.9 %% over distinct hypotheses)\n");
    for (std::size_t ci = 0; ci < std::size(kClasses); ++ci)
    {
        const auto& c = kClasses[ci];
        if (const char* only = std::getenv("PMB_ONLY"); only and std::strcmp(only, c.name)) continue;
        std::printf("  %s (r(0.1 s) %.2f, measured ACF)\n", c.name, acfs[ci].valid() ? acfs[ci](kDt) : 0.0);
        for (const World w : {World::Specified, World::Independent, World::Persistent, World::PersistentKnown, World::Density, World::False2, World::FalseHalf,
                              World::Size, World::Unseen})
        {
            if (quick and w != World::Specified) continue;
            std::mt19937 rng(17);
            Cal cal; long hb = 0;
            RunOpts o; o.world = w;
            const int eps = w == World::Specified ? episodes : std::max(1, episodes / 3);   // the misspecified rows are reported only
            for (int e = 0; e < eps; ++e) run(c, tables[ci], acfs[ci], o, rng, &cal, hb);
            std::vector<int> b1, b2;
            const int f1 = cal.created.print((std::string(wname(w)) + " r at creation").c_str(), w == World::Specified, &b1);
            const int f2 = cal.final_.print((std::string(wname(w)) + " r promoted/end").c_str(), w == World::Specified, &b2);
            if (w == World::Specified)
            {
                for (const int k : b1) failed_rows.push_back(std::string(c.name) + ":c" + std::to_string(k));
                for (const int k : b2) failed_rows.push_back(std::string(c.name) + ":p" + std::to_string(k));
                if (not known_failure) CHECK(f1 == 0 and f2 == 0);
            }
        }
    }

    if (known_failure)
    {   // the recorded set (1000 visits, specified world, 76df54b0 + PMB): predicted/empirical in the report
        const std::vector<std::string> recorded = {"table:c0", "refrigerator:c0", "hood:c0", "hood:c1", "hood:c2", "hood:p0",
                                                   "nightstand:c0", "nightstand:c2", "bed:c0", "toilet:c0", "toilet:c1"};
        std::string got;
        for (const auto& r : failed_rows) got += r + " ";
        std::printf("\nfailing rows: %s\n", got.c_str());
        if (bad == 0 and failed_rows == recorded) { std::printf("pmb_calibration: still failing as recorded\n"); return 0; }
        std::printf("pmb_calibration: the failing set CHANGED (or another check failed) — re-examine and re-record\n");
        return 1;
    }

    std::printf("\n(2) churn — stop-and-look robot at the centre of the 6 × 5 room, 4 objects, MEASURED mask error, correlated detection, "
                "10 min × %d seeds.\n    Node removal here is the test's own PMB update + the existing rule, not the agent's channels "
                "(review M5).\n", quick ? 1 : 10);
    for (std::size_t ci = 0; ci < std::size(kClasses); ++ci)
        for (const Arm arm : {Arm::BASE, Arm::BM1, Arm::PMB})
        {
            long created = 0, created_true = 0, removed = 0; double minutes = 0;
            const unsigned seeds = quick ? 1u : 10u;
            for (unsigned s = 1; s <= seeds; ++s)
            {
                std::mt19937 rng(s); long hb = 0;
                RunOpts o; o.arm = arm; o.T = 6000; o.fixed_objects = 4; o.live_like = true;
                const auto ep = run(kClasses[ci], tables[ci], acfs[ci], o, rng, nullptr, hb);
                created += ep.created; created_true += ep.created_true; removed += ep.removed; minutes += 10.0;
            }
            std::printf("    %-12s %-4s nodes/min %6.2f (true %.2f, clutter %6.2f)  removed/min %6.2f  nodes per object %6.2f\n",
                        kClasses[ci].name, arm == Arm::BASE ? "BASE" : arm == Arm::BM1 ? "BM1" : "PMB", created / minutes,
                        created_true / minutes, (created - created_true) / minutes, removed / minutes, created / (4.0 * seeds));
        }

    std::printf("\n(3) birth latency, first frame in view → node (frames at 10 Hz), same live-like world, 60 s visits\n");
    for (std::size_t ci = 0; ci < std::size(kClasses); ++ci)
        for (const Arm arm : {Arm::PMB, Arm::BASE})
        {
            std::vector<int> lat; int never = 0, unseen = 0;
            std::mt19937 rng(5); long hb = 0;
            for (int e = 0; e < (quick ? 20 : 300); ++e)
            {
                RunOpts o; o.arm = arm; o.T = 600; o.fixed_objects = 4; o.live_like = true;
                for (const int l : run(kClasses[ci], tables[ci], acfs[ci], o, rng, nullptr, hb).latency)
                {
                    if (l == -2) ++unseen;
                    else if (l == -1) ++never;
                    else lat.push_back(l);
                }
            }
            std::ranges::sort(lat);
            const auto q = [&](double f) { return lat.empty() ? -1 : lat[std::min(lat.size() - 1, static_cast<std::size_t>(f * lat.size()))]; };
            std::printf("    %-12s %-4s median %4d  p90 %4d  never born in 60 s %d/%zu (never in view %d)\n", kClasses[ci].name,
                        arm == Arm::BASE ? "BASE" : "PMB", q(0.5), q(0.9), never, lat.size() + never, unseen);
        }

    std::printf("\n(4) an empty room, one 24 s turn: the undetected mass falls; the density just behind furniture vs the arrival density\n");
    for (std::size_t ci = 0; ci < std::size(kClasses); ++ci)
    {
        std::mt19937 rng(3); long hb = 0;
        RunOpts o; o.empty_room = true;
        const auto ep = run(kClasses[ci], tables[ci], acfs[ci], o, rng, nullptr, hb);
        std::printf("    %-12s undetected %.3f -> %.3f | behind furniture %.4f (arrival %.4f)\n", kClasses[ci].name,
                    ep.lam_before, ep.lam_after, ep.lam_hidden, kLambda / 30.f);
        CHECK(ep.lam_after < ep.lam_before);
    }

    {   // (5) review I4: a grown outline gives the new area the visit's arrival density, never 0
        pmb::UndetectedGrid g;
        g.set_polygon(kRect, 0.5f);
        g.arrive(kLambda);
        const float before = g.density({3.f, 2.f});
        const std::vector<Eigen::Vector2f> grown = {{0, 0}, {7, 0}, {7, 5}, {0, 5}};
        g.set_polygon(grown, 0.5f);
        std::printf("\n(5) outline grows 6 → 7 m: density in the new strip %.5f, old area %.5f (was %.5f)\n",
                    g.density({6.5f, 2.f}), g.density({3.f, 2.f}), before);
        CHECK(g.density({6.5f, 2.f}) > 0.f and std::abs(g.density({3.f, 2.f}) - before) < 1e-7f);
    }

    {   // (6) review N2: the cost of one pmb frame against base, the agent's own code path (store.step: view area, the intensity decay,
        // candidates, known nodes, confusers) vs the tracker update base runs. A harness, not the live agent: no graph reads.
        std::printf("\n(6) cost per mask frame (ms, mean of 200 frames): base = tracker.update; pmb = tracker.update + CandidateStore::step\n");
        for (const float side : {1.0f, 1.6f})
            for (std::size_t ci = 0; ci < std::size(kClasses); ++ci)
            {
                const auto& c = kClasses[ci];
                std::mt19937 rng(9);
                std::uniform_real_distribution<float> U(0.f, 1.f);
                const float W = 6.f * side, H = 5.f * side;
                const std::vector<Eigen::Vector2f> poly = {{0, 0}, {W, 0}, {W, H}, {0, H}};
                pmb::UndetectedGrid g; g.set_polygon(poly, std::min(c.w, c.h)); g.arrive(kLambda);
                pmb::Rates rates; rates.pd = tables[ci]; rates.lambda_fa = tables[ci].clutter_rate; rates.lambda_new = kLambda;
                rates.acf = &acfs[ci]; rates.rho = acfs[ci].valid() ? float(acfs[ci](kDt)) : 0.0f;
                pmb::View v; v.hfov = 2.0f * std::atan(640.f / kFocal); v.cam = {W / 2, H / 2};
                for (int k = 0; k < 6; ++k)
                {   // six pieces of furniture
                    const Eigen::Vector2f ct{0.5f + (W - 1) * U(rng), 0.5f + (H - 1) * U(rng)};
                    v.occluders.push_back({{Eigen::Vector2f(ct.x() - .4f, ct.y() - .3f), Eigen::Vector2f(ct.x() + .4f, ct.y() - .3f),
                                            Eigen::Vector2f(ct.x() + .4f, ct.y() + .3f), Eigen::Vector2f(ct.x() - .4f, ct.y() + .3f)}, 0.f, 0.f});
                }
                const pmb::ClassBox box{c.w, c.h, c.z0, c.z1};
                const float var = c.noise_m * c.noise_m;
                std::vector<pmb::Known> known = {{{1, 1}, var * Eigen::Matrix2f::Identity(), 0.9f}, {{W - 1, 1}, var * Eigen::Matrix2f::Identity(), 0.9f},
                                                 {{1, H - 1}, var * Eigen::Matrix2f::Identity(), 0.9f}};
                std::vector<pmb::Confuser> conf = {{1, {W - 1, H - 1}, 0.02f * Eigen::Matrix2f::Identity(), .5f, .5f, 0.f, .6f, kConfP, kConfRho},
                                                   {2, {W / 2, H - 1}, 0.02f * Eigen::Matrix2f::Identity(), .5f, .5f, 0.f, .6f, kConfP, kConfRho}};
                pmb::CandidateStore store;
                rc::InstanceTracker tr; rc::TrackerParams tp; tp.detection_noise_m = c.noise_m; tp.birth_frames = 8.f; tr.set_params(tp);
                std::vector<rc::TrackView> tracks;
                for (const auto& k : known) { rc::TrackView t; t.id = tracks.size() + 1; t.xy = k.xy; t.cov = k.P; t.has_cov = true; tracks.push_back(t); }
                double t_base = 0, t_pmb = 0;
                for (int f = 0; f < 200; ++f)
                {
                    v.heading = 2.f * static_cast<float>(M_PI) * f / 240.f;
                    std::vector<rc::DetectionView> dets(2);
                    std::vector<pmb::Det> pd;
                    for (int k = 0; k < 2; ++k)
                    {
                        dets[k].xy = {W * U(rng), H * U(rng)}; dets[k].slice_index = k;
                        pd.push_back({dets[k].xy, var, 1.f, k});
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    const auto res = tr.update(tracks, dets, true);
                    const auto t1 = std::chrono::steady_clock::now();
                    (void)res;
                    store.step(pd, g, v, box, rates, 9.f, known, conf, kDt);
                    const auto t2 = std::chrono::steady_clock::now();
                    t_base += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    t_pmb  += std::chrono::duration<double, std::milli>(t2 - t0).count();
                }
                std::printf("    %-12s room %4.0f m²  base %.3f ms  pmb %.3f ms  (candidates at the end %zu)\n", c.name, W * H,
                            t_base / 200, t_pmb / 200, store.candidates().size());
            }
    }

    std::printf("\n%s\n", bad == 0 ? "pmb_test: OK" : "pmb_test: FAILED");
    return bad == 0 ? 0 : 1;
}
