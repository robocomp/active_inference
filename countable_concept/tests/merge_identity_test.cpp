// merge_identity_test — RO5: the remaining source of duplicate objects in the warm start (GR5 finding 3, RO3 concerns 1-2).
//
// Part 1, the MERGE. Two instances are one object or two; the sweep must answer it by comparing the two hypotheses on both
// tracks' evidence (their position beliefs and covariances, a cold-start sigma included, and the latest look), not by a
// footprint-overlap fraction. The truth here is the scene (where the chairs really are), never the model's prior:
//   1a two real chairs 0.92 m apart (GR5: Chair(0)/chair(2)). B is a resurrected cold start: its belief drifted 0.22 m toward
//      A with sigma 30 cm (the logged RT-cov) and its cold-start footprint is the logged 1.09 x 0.52 m cloud extent, so the
//      footprints overlap. The latest look saw both chairs. They must stay TWO.          (the old rule merges them: RED)
//   1b the same two chairs at the birth-seed sigma (11 cm), B not detected in the latest look: TWO.
//   1c the logged store3w p2 state at the merge (chair_1 / chair_2 and the two detections of the 619.649 cycle): TWO.
//   1d ONE chair seen twice: two tracks 0.25 m apart on it, one detection: ONE (merged).
//   1e ONE chair whose mask split into two detections 0.22 m apart: ONE (two chairs cannot stand 0.25 m apart).
// Part 2, the OFFER GAP after an in-room death. The owner itself just removed the object; a birth at that spot before ltom's
// offer arrives must still be able to take the dead uid (store2 chair_27 -> chair_28, 1.4 s; store3w chair_2 -> chair_8).
//   2a a death recorded, ltom offers nothing yet, a birth 1 cm away: RESURRECTS the dead uid.         (stub: new uid, RED)
//   2b ltom offers the same uid: one candidate, ltom's (no double count).
//   2c the record is of another room: not offered.
//   2d a phantom doubted all its life (pooled worth 0.065), a newborn 0.6 m away: stays NEW (RO3's control).
//   2e a taken record is gone.
// Run: ./merge_identity_test
#include <chrono>
#include <cmath>
#include <cstdio>
#include <unordered_map>
#include <vector>
#include <Eigen/Dense>
#include "countable_tracker_cycle.h"
#include "../../common/recall_match/own_deaths.h"
#include "../../common/capture_clock/mask_detection_table.h"
#include <filesystem>

namespace trk = rc::countable::trk;

static int g_fail = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// The members of rc::CountableInstance that trk::merge_sweep reads, under the same names. The belief is a stub with the
// position covariance the test sets (track_cov reads covariance() and published_chain_var()).
struct StubBelief
{
    Eigen::Matrix<float, 6, 6> S = Eigen::Matrix<float, 6, 6>::Identity() * 1e-4f;
    const Eigen::Matrix<float, 6, 6>& covariance() const { return S; }
    Eigen::Vector2f published_chain_var(float, float) const { return Eigen::Vector2f::Zero(); }
    int absorbed = 10;   // Fable step 1: converged updates (the merge survivor key reads them first)
    int absorbed_updates() const { return absorbed; }
};
struct TestInst
{
    struct State { float cx = 0, cy = 0, w = 0.48f, h = 0.48f, yaw = 0; };
    struct Model { State s; const State& state() const { return s; } } model;
    StubBelief ai2_belief;
    bool ai2_initialized = true;
    int matched_frames = 10;
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;
};

// yaw_sigma: the belief's yaw σ (rad). The chairs' logged RT-cov yaw σ is ~100° (1.75 rad): their orientation is unknown.
static TestInst inst(float cx, float cy, float w, float h, float yaw, float sigma, int frames, float yaw_sigma = 1.75f)
{
    TestInst t;
    t.model.s = {cx, cy, w, h, yaw};
    t.ai2_belief.S(0, 0) = sigma * sigma;
    t.ai2_belief.S(1, 1) = sigma * sigma;
    t.ai2_belief.S(5, 5) = yaw_sigma * yaw_sigma;
    t.matched_frames = frames;
    return t;
}

static trk::CoreParams chair_params()
{
    trk::CoreParams p;
    p.concept_class = "chair";
    p.detection_noise_m = 0.20f;        // countable.toml Tracker.DetectionNoiseM (chair)
    p.prior_footprint_m = 0.483f;       // AI2PriorFootprintM
    p.prior_depth_m = 0.483f;           // AI2PriorDepthM
    p.recall_pi_move = 0.5f;            // Tracker.RecallPiMove (chair)
    p.recall_log_prior_new = 0.0f;
    p.merge_overlap = 0.05f;            // Tracker.MergeOverlap (chair, countable.toml): the switch
    p.merge_clutter_rate = (18 + 0.5f) / 1933.0f;   // mask_pd_by_visibility.csv: chair,clutter 18 / 1933 frames (Jeffreys)
    p.merge_split_prob = 0.0178f;                   // Tracker.MergeSplitProb (chair, ⚑)
    p.merge_log_prior_two = 0.0f;                   // Tracker.MergeLogPriorTwo
    p.plaus.prior_footprint_std = 0.0926f;          // AI2PriorFootprintStd (chair)
    p.plaus.prior_depth_std = 0.0926f;              // AI2PriorDepthStd (chair)
    return p;
}

static constexpr float kRoom1Area = 60.4f;   // room_1's outline (RO3/GR5)

static int merges(TestInst a, TestInst b, const std::vector<Eigen::Vector2f>& dets, const char* what,
                  const trk::CoreParams& p = chair_params(), float area = kRoom1Area)
{
    {   // the comparison itself, for the record (the sweep below decides through the same function)
        const auto o = rc::one_or_two(trk::merge_track(a, p), trk::merge_track(b, p), dets, trk::merge_model(p, area));
        std::printf("  %s: log odds(one:two) = beliefs %+.2f + look %+.2f = %+.2f, P(one) %.3f\n", what, o.log_belief, o.log_look,
                    o.log_odds, o.p_one);
        // what the pre-RO5 rule (footprint overlap ≥ MergeOverlap 0.05 on the FITTED footprints) would have said: which cases discriminate
        const float ov = rc::geom::overlap_ratio({a.model.s.cx, a.model.s.cy, a.model.s.w, a.model.s.h, a.model.s.yaw},
                                                 {b.model.s.cx, b.model.s.cy, b.model.s.w, b.model.s.h, b.model.s.yaw});
        std::printf("  %s: old overlap rule: overlap %.3f -> %s\n", what, ov, ov >= 0.05f ? "merge" : "two");
    }
    std::unordered_map<std::uint64_t, TestInst> m{{1, a}, {2, b}};
    int n = 0;
    trk::merge_sweep(m, dets, area, p, [&](std::uint64_t, std::uint64_t drop, float payload)
    {
        std::printf("  %s: MERGE drop=%llu (payload %.3f)\n", what, static_cast<unsigned long long>(drop), payload);
        m.erase(drop);
        ++n;
    });
    std::printf("%-58s merges=%d\n", what, n);
    return n;
}

static void part1()
{
    // 1a: chair A (truth (0,0)) fitted at sigma 2 cm; chair B (truth (0.92,0)) a resurrected cold start whose belief drifted to
    // (0.70,0) with sigma 30 cm and a 1.09 x 0.52 m cloud footprint along x. Both detected (detector noise a few cm).
    {
        const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60);
        const TestInst B = inst(0.70f, 0.0f, 1.092f, 0.518f, 0.0f, 0.30f, 5);
        CHECK(merges(A, B, {{0.02f, 0.01f}, {0.90f, 0.03f}}, "1a two chairs 0.92 m, cold-start B drifted, both seen") == 0);
    }
    // 1b: B at the birth-seed sigma (11 cm), at its true spot, not detected in the latest look.
    {
        const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60);
        const TestInst B = inst(0.92f, 0.0f, 1.092f, 0.518f, 0.0f, 0.11f, 5);
        CHECK(merges(A, B, {{0.02f, 0.01f}}, "1b two chairs 0.92 m, B at seed sigma, B occluded") == 0);
    }
    // 1c: the logged state (store3w_p2 chair_concept.log): chair_1 AI2 at 620.660, chair_2 cold-start state at 619.798 with the
    // RT-cov sigma logged at 620.684 (30.7 / 33.8 cm); the detections of the last printed cycle with both (619.649).
    {
        TestInst A = inst(-1.591f, -3.072f, 0.486f, 0.400f, -1.252f, 0.019f, 60);
        TestInst B = inst(-2.49f, -3.42f, 0.978f, 0.467f, 0.88f, 0.307f, 3);
        B.ai2_belief.S(1, 1) = 0.338f * 0.338f;
        CHECK(merges(A, B, {{-1.58f, -2.78f}, {-2.52f, -3.43f}}, "1c logged chair_1 / chair_2 (store3w p2)") == 0);
    }
    // 1f (NOT asserted, reported): the limit of what positions can say. B drifted (σ 30 cm, mean 0.22 m toward A) AND not detected
    // in the latest look: the beliefs cannot separate them and one detection mildly favours one object. The model merges here;
    // the cure is the cold-start divergence (RO3 concern 1), and own_deaths.h then offers B's uid back to its next detection.
    {
        const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60);
        const TestInst B = inst(0.70f, 0.0f, 1.092f, 0.518f, 0.0f, 0.30f, 5);
        merges(A, B, {{0.02f, 0.01f}}, "1f (reported) drifted cold-start B, B occluded");
    }
    // 1d: ONE chair at (0,0): a fitted track (5 cm) and a duplicate that drifted onto it (11 cm), one detection on the chair.
    {
        const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.05f, 60);
        const TestInst B = inst(0.25f, 0.05f, 0.483f, 0.483f, 0.3f, 0.11f, 5);
        CHECK(merges(A, B, {{0.03f, 0.0f}}, "1d one chair seen twice, one detection") == 1);
    }
    // 1e: the same, but the chair's mask split in two detections 0.22 m apart.
    {
        const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.05f, 60);
        const TestInst B = inst(0.25f, 0.05f, 0.483f, 0.483f, 0.3f, 0.11f, 5);
        CHECK(merges(A, B, {{0.0f, 0.0f}, {0.22f, 0.05f}}, "1e one chair, mask split in two detections") == 1);
    }
}

// Round 1 (review I2): ONE extended object whose two tracks sit on different parts of it must merge; the tracks are tight.
static trk::CoreParams bed_params()
{
    trk::CoreParams p = chair_params();
    p.concept_class = "bed";
    p.detection_noise_m = 0.6f;     // bed_concept/etc/config.toml Tracker.DetectionNoiseM
    p.prior_footprint_m = 1.75f;    // AI2PriorFootprintM (width)
    p.prior_depth_m = 2.1f;         // AI2PriorDepthM (head to foot)
    p.merge_clutter_rate = (141 + 0.5f) / 1933.0f;  // bed,clutter
    p.plaus.prior_footprint_std = 0.2f;             // bed_concept AI2PriorFootprintStd
    p.plaus.prior_depth_std = 0.2f;                 // (bed declares no depth std: the footprint's)
    return p;
}
static trk::CoreParams hood_params()
{
    trk::CoreParams p = chair_params();
    p.concept_class = "hood";
    p.detection_noise_m = 0.35f;    // hood_concept/etc/countable.toml
    p.prior_footprint_m = 0.90f;    // along the wall
    p.prior_depth_m = 0.50f;        // out from the wall
    p.merge_clutter_rate = (10 + 0.5f) / 1933.0f;   // hood,clutter
    p.plaus.prior_footprint_std = 0.30f;            // hood AI2PriorFootprintStd
    p.plaus.prior_depth_std = 0.15f;                // hood AI2PriorDepthStd
    return p;
}
static void part1_round1()
{
    // 1g: one chair at (0,0); two tracks on its two sides, 0.30 m apart, each σ 3 cm; one detection between them.
    {
        const TestInst A = inst(-0.15f, 0.0f, 0.30f, 0.40f, 0.0f, 0.03f, 60);
        const TestInst B = inst(0.15f, 0.0f, 0.30f, 0.40f, 0.0f, 0.03f, 20);
        CHECK(merges(A, B, {{0.0f, 0.02f}}, "1g one chair, tracks 0.30 m apart at sigma 3 cm") == 1);
    }
    // 1h: one bed (1.75 x 2.1 m, its long axis along y, yaw known to 5 deg); its head and foot halves as two tracks 1.0 m apart at
    // σ 5 cm, each detected (a mask per half).
    {
        const TestInst A = inst(0.0f, -0.5f, 1.75f, 1.0f, 0.0f, 0.05f, 60, 0.09f);
        const TestInst B = inst(0.0f, 0.5f, 1.75f, 1.0f, 0.0f, 0.05f, 20, 0.09f);
        CHECK(merges(A, B, {{0.02f, -0.55f}, {-0.03f, 0.52f}}, "1h one bed, halves 1.0 m apart at sigma 5 cm", bed_params(), 31.8f) == 1);
    }
    // 1i: one hood (0.90 m along the wall = x, yaw known to 5 deg); two tracks 0.5 m apart along it at σ 5 cm, one detection.
    {
        const TestInst A = inst(-0.25f, 0.0f, 0.45f, 0.5f, 0.0f, 0.05f, 60, 0.09f);
        const TestInst B = inst(0.25f, 0.0f, 0.45f, 0.5f, 0.0f, 0.05f, 20, 0.09f);
        CHECK(merges(A, B, {{0.05f, 0.0f}}, "1i one hood, tracks 0.5 m apart at sigma 5 cm", hood_params()) == 1);
    }
}

// Round 2 (re-review N1): two REAL chairs, each fitted WHOLE (0.483 m, the class footprint, σ 3 cm), standing 0.50 and 0.60 m apart
// as chairs round a table do. Both seen in the latest look, and neither seen: TWO, always.
static void part1_round2()
{
    for (const float sep : {0.50f, 0.60f})
    {
        const TestInst A = inst(0.0f, 0.0f, 0.483f, 0.483f, 0.0f, 0.03f, 60), B = inst(sep, 0.0f, 0.483f, 0.483f, 0.0f, 0.03f, 60);
        char what[96];
        std::snprintf(what, sizeof what, "1j two whole chairs %.2f m apart, both seen", sep);
        CHECK(merges(A, B, {{0.01f, 0.01f}, {sep - 0.01f, -0.01f}}, what) == 0);
        std::snprintf(what, sizeof what, "1k two whole chairs %.2f m apart, none seen", sep);
        CHECK(merges(A, B, {}, what) == 0);
    }
}

// Round 2: P_D sweep (the flagged ½): every decision above holds for P_D in 0.2 … 0.9.
static void pd_sweep()
{
    struct Case { const char* name; TestInst a, b; std::vector<Eigen::Vector2f> d; trk::CoreParams p; float area; bool one; };
    const std::vector<Case> cs{
        {"1a", inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60), inst(0.70f, 0.0f, 1.092f, 0.518f, 0.0f, 0.30f, 5),
         {{0.02f, 0.01f}, {0.90f, 0.03f}}, chair_params(), kRoom1Area, false},
        {"1e", inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.05f, 60), inst(0.25f, 0.05f, 0.483f, 0.483f, 0.3f, 0.11f, 5),
         {{0.0f, 0.0f}, {0.22f, 0.05f}}, chair_params(), kRoom1Area, true},
        {"1g", inst(-0.15f, 0.0f, 0.30f, 0.40f, 0.0f, 0.03f, 60), inst(0.15f, 0.0f, 0.30f, 0.40f, 0.0f, 0.03f, 20),
         {{0.0f, 0.02f}}, chair_params(), kRoom1Area, true},
        {"1h", inst(0.0f, -0.5f, 1.75f, 1.0f, 0.0f, 0.05f, 60, 0.09f), inst(0.0f, 0.5f, 1.75f, 1.0f, 0.0f, 0.05f, 20, 0.09f),
         {{0.02f, -0.55f}, {-0.03f, 0.52f}}, bed_params(), 31.8f, true},
        {"1i", inst(-0.25f, 0.0f, 0.45f, 0.5f, 0.0f, 0.05f, 60, 0.09f), inst(0.25f, 0.0f, 0.45f, 0.5f, 0.0f, 0.05f, 20, 0.09f),
         {{0.05f, 0.0f}}, hood_params(), kRoom1Area, true},
        {"1j.50", inst(0.0f, 0.0f, 0.483f, 0.483f, 0.0f, 0.03f, 60), inst(0.50f, 0.0f, 0.483f, 0.483f, 0.0f, 0.03f, 60),
         {{0.01f, 0.01f}, {0.49f, -0.01f}}, chair_params(), kRoom1Area, false},
        {"1k.50", inst(0.0f, 0.0f, 0.483f, 0.483f, 0.0f, 0.03f, 60), inst(0.50f, 0.0f, 0.483f, 0.483f, 0.0f, 0.03f, 60),
         {}, chair_params(), kRoom1Area, false}};
    for (const auto& c : cs)
    {
        double lo = 1e9, hi = -1e9; int held = 0, n = 0;
        for (const float pd : {0.2f, 0.35f, 0.5f, 0.7f, 0.9f})
        for (const float ps : {0.0054f, 0.0178f, 0.0373f, 0.1f})   // and the flagged split prob: its Jeffreys 95% interval, the mean, and 0.1
        {
            auto m = trk::merge_model(c.p, c.area);
            m.p_d = pd;
            m.p_split = ps;
            const auto o = rc::one_or_two(trk::merge_track(c.a, c.p), trk::merge_track(c.b, c.p), c.d, m);
            held += (o.log_odds > 0.0) == c.one; ++n;
            lo = std::min(lo, o.log_odds); hi = std::max(hi, o.log_odds);
        }
        std::printf("P_D x p_s sweep %-6s (%s): held %d/%d, log odds [%+.2f, %+.2f]\n", c.name, c.one ? "one" : "two", held, n, lo, hi);
        CHECK(held == n);
    }
}

// Reported, not asserted: with p_s = 0 (a split mask impossible) a split chair can only be "one" through clutter, and 1e's look turns.
static void split_zero_report()
{
    auto p = chair_params();
    const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.05f, 60), B = inst(0.25f, 0.05f, 0.483f, 0.483f, 0.3f, 0.11f, 5);
    auto m = trk::merge_model(p, kRoom1Area);
    m.p_split = 0.0f;
    const auto o = rc::one_or_two(trk::merge_track(A, p), trk::merge_track(B, p), std::vector<Eigen::Vector2f>{{0.0f, 0.0f}, {0.22f, 0.05f}}, m);
    std::printf("reported: 1e with p_s = 0: log odds %+.2f (beliefs %+.2f, look %+.2f)\n", o.log_odds, o.log_belief, o.log_look);
}

// Round 1 (review I1): 1a and 1e must hold across the MEASURED clutter range, not at one value: λ_fa over every class's measured
// residual rate (mask_pd_by_visibility.csv, k = 1 … 141 per 1933 frames) and the area in view from 5 m² to the whole room.
static void kappa_sweep()
{
    const std::vector<int> ks{1, 2, 4, 10, 18, 20, 141};
    const std::vector<float> views{5.0f, 15.0f, 30.0f, kRoom1Area};
    int held_a = 0, held_e = 0, n = 0;
    double lo_a = 1e9, hi_a = -1e9, lo_e = 1e9, hi_e = -1e9;
    for (const int k : ks)
        for (const float av : views)
        {
            trk::CoreParams p = chair_params();
            p.merge_clutter_rate = (k + 0.5f) / 1933.0f * (kRoom1Area / av);   // κ = λ_fa / A_view, through merge_model's λ / A
            const TestInst A1 = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60), B1 = inst(0.70f, 0.0f, 1.092f, 0.518f, 0.0f, 0.30f, 5);
            const auto oa = rc::one_or_two(trk::merge_track(A1, p), trk::merge_track(B1, p), std::vector<Eigen::Vector2f>{{0.02f, 0.01f}, {0.90f, 0.03f}},
                                           trk::merge_model(p, kRoom1Area));
            const TestInst A2 = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.05f, 60), B2 = inst(0.25f, 0.05f, 0.483f, 0.483f, 0.3f, 0.11f, 5);
            const auto oe = rc::one_or_two(trk::merge_track(A2, p), trk::merge_track(B2, p), std::vector<Eigen::Vector2f>{{0.0f, 0.0f}, {0.22f, 0.05f}},
                                           trk::merge_model(p, kRoom1Area));
            held_a += oa.log_odds < 0.0; held_e += oe.log_odds > 0.0; ++n;
            lo_a = std::min(lo_a, oa.log_odds); hi_a = std::max(hi_a, oa.log_odds);
            lo_e = std::min(lo_e, oe.log_odds); hi_e = std::max(hi_e, oe.log_odds);
        }
    std::printf("kappa sweep (%d values): 1a two held %d/%d, log odds [%+.2f, %+.2f]; 1e one held %d/%d, log odds [%+.2f, %+.2f]\n",
                n, held_a, n, lo_a, hi_a, held_e, n, lo_e, hi_e);
    CHECK(held_a == n);
    CHECK(held_e == n);
}

// Round 1 (minor): the log odds stay finite when the inside mass rounds to 1 (the bed halves sit deep inside the exclusion disc).
static void finite_check()
{
    const TestInst A = inst(0.0f, -0.5f, 1.75f, 1.0f, 0.0f, 0.05f, 60, 0.09f), B = inst(0.0f, 0.5f, 1.75f, 1.0f, 0.0f, 0.05f, 20, 0.09f);
    const auto p = bed_params();
    const auto o = rc::one_or_two(trk::merge_track(A, p), trk::merge_track(B, p), std::vector<Eigen::Vector2f>{}, trk::merge_model(p, 31.8f));
    std::printf("finite: bed halves log odds %+.2f\n", o.log_odds);
    CHECK(std::isfinite(o.log_odds));
}

// Part 2 ---------------------------------------------------------------------------------------------------------------
static std::vector<Eigen::Vector2f> room_square()
{
    const float h = 0.5f * std::sqrt(kRoom1Area);
    return {{-h, -h}, {h, -h}, {h, h}, {-h, h}};
}

static rc::RecallCand dead(std::uint64_t uid, Eigen::Vector2f mu, float sigma, float log_prior)
{
    rc::RecallCand c;
    c.cand.uid = uid;
    c.n = static_cast<int>(uid & rc::kUidNumberMask);
    c.cand.mu = mu;
    c.cand.cov = Eigen::Matrix2f::Identity() * sigma * sigma;
    c.cand.log_prior = log_prior;
    return c;
}

// decide_births, as run_cycle calls it, for one birth at xy with the given candidates.
static std::optional<rc::Resurrect> birth_at(Eigen::Vector2f xy, std::vector<rc::RecallCand> cands)
{
    trk::CoreParams p = chair_params();
    p.frag_enabled = false;
    rc::BirthFragment frag;
    const std::vector<trk::BirthReq> reqs{{0, Eigen::Vector3f(xy.x(), xy.y(), 0.4f), false, 0}};
    const auto d = trk::decide_births(frag, reqs, room_square(), true, cands, p);
    if (d.size() != 1 or d[0].fate != trk::BirthFate::born) return std::nullopt;
    if (d[0].resurrect) std::printf("    resurrect uid=%llu p=%.3f\n", static_cast<unsigned long long>(d[0].resurrect->uid), d[0].resurrect_p);
    return d[0].resurrect;
}

static void part2()
{
    constexpr std::uint64_t kRoom = 77, kOther = 78;
    const std::uint64_t uid27 = (std::uint64_t{22} << 40) | 27;
    // A real chair's life: the owner's statements, pooled (RO3's quantity), believed most of the time.
    std::vector<float> life;
    for (int i = 0; i < 40; ++i) life.push_back(i % 5 == 0 ? 0.0177f : 0.9643f);
    double sum = 0; for (float v : life) sum += v;
    const float lp_real = rc::pooled_log_prior(sum, static_cast<int>(life.size()));
    std::printf("2  pooled worth of a believed life: %.3f\n", std::exp(lp_real));
    CHECK(std::abs(std::exp(lp_real) - float(sum / life.size())) < 1e-4f);
    CHECK(rc::pooled_log_prior(0.0, 0) == 0.f);   // nothing published = not stated (position alone), as recall_candidates reads it

    // 2a: chair_27 removed by the class factor at (-1.81,-2.47); ltom has not offered it yet; chair_28's detection at 0.01 m.
    {
        rc::OwnDeaths own;
        own.record(kRoom, dead(uid27, {-1.81f, -2.47f}, 0.05f, lp_real));
        const auto r = birth_at({-1.80f, -2.47f}, own.with(kRoom, {}));
        std::printf("2a birth 1 cm from a death ltom has not offered yet: %s\n", r ? "RESURRECT" : "new");
        CHECK(r.has_value() and r->uid == uid27);
    }
    // 2b: ltom's offer of the same uid has arrived: one candidate (ltom's), not two.
    {
        rc::OwnDeaths own;
        own.record(kRoom, dead(uid27, {-1.81f, -2.47f}, 0.05f, lp_real));
        rc::RecallCand offer = dead(uid27, {-1.70f, -2.40f}, 0.08f, std::log(0.8f));
        const auto c = own.with(kRoom, {offer});
        std::printf("2b ltom offers the same uid: %zu candidate(s), records left %zu\n", c.size(), own.size());
        CHECK(c.size() == 1 and c[0].cand.mu.isApprox(offer.cand.mu));
        CHECK(own.size() == 0);
    }
    // 2c: the record is of another room.
    {
        rc::OwnDeaths own;
        own.record(kOther, dead(uid27, {-1.81f, -2.47f}, 0.05f, lp_real));
        const auto c = own.with(kRoom, {});
        std::printf("2c record of another room: %zu candidate(s)\n", c.size());
        CHECK(c.empty());
    }
    // 2d: a phantom doubted all its life (RO3's control, worth 0.065), a newborn 0.6 m away: new.
    {
        rc::OwnDeaths own;
        own.record(kRoom, dead(uid27, {0.0f, 0.0f}, 0.05f, rc::pooled_log_prior(0.065 * 40, 40)));
        const auto c = own.with(kRoom, {});
        CHECK(c.size() == 1);
        const auto r = birth_at({0.6f, 0.0f}, c);
        std::printf("2d phantom record, newborn 0.6 m away: %s\n", r ? "RESURRECT" : "new");
        CHECK(not r.has_value());
    }
    // 2e: taken once.
    {
        rc::OwnDeaths own;
        own.record(kRoom, dead(uid27, {-1.81f, -2.47f}, 0.05f, lp_real));
        own.taken(uid27);
        CHECK(own.with(kRoom, {}).empty());
    }
}

// GENERIC detection prior (owner 12-09): a class with no rows in the table runs on Jeffreys with no data; a class with rows is unchanged.
static void generic_prior()
{
    namespace cap = rc::capture;
    const std::string csv = std::string(REPO_DIR) + "/common/concept_manifest/mask_pd_by_visibility.csv";
    // a class WITH rows: the measured table, bit-identical to the plain loader, no fallback
    bool generic = true;
    const auto m = cap::detection_table_or_generic(csv, "chair", &generic);
    const auto ref = cap::load_detection_table(csv, "chair");
    CHECK(m and ref and not generic);
    CHECK(m->clutter_rate == ref->clutter_rate and m->pd == ref->pd and m->rho == ref->rho and m->fov_edges == ref->fov_edges);
    CHECK(m->clutter_rate == (18 + 0.5f) / 1933.0f);
    // a class WITHOUT rows: the readable file, the class absent -> the generic prior; an unreadable file stays an error
    std::string why;
    const auto g = cap::detection_table_or_generic(csv, "plant", &generic, &why);
    CHECK(g and generic and g->valid());
    CHECK(g->pd.size() == 1 and g->pd[0] == 0.5f and g->clutter_rate == 0.5f and g->rho == 0.0f and g->confusion.empty());
    CHECK(not cap::detection_table_or_generic("/nonexistent/none.csv", "plant", &generic, &why));
    // its merge decision is defined: one-vs-two with the generic clutter, finite log odds, P(one) in (0, 1)
    trk::CoreParams p = chair_params();
    p.merge_clutter_rate = g->clutter_rate;
    const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60);
    const TestInst B1 = inst(0.05f, 0.0f, 0.486f, 0.400f, 0.0f, 0.10f, 5), B2 = inst(0.92f, 0.0f, 0.486f, 0.400f, 0.0f, 0.10f, 5);
    for (const auto& [B, name] : {std::pair{B1, "near (one)"}, std::pair{B2, "far (two)"}})
    {
        const auto o = rc::one_or_two(trk::merge_track(A, p), trk::merge_track(B, p), std::vector<Eigen::Vector2f>{{0.0f, 0.0f}},
                                      trk::merge_model(p, kRoom1Area));
        std::printf("generic prior, %s: log odds %+.2f, P(one) %.3f\n", name, o.log_odds, o.p_one);
        CHECK(std::isfinite(o.log_odds) and o.p_one > 0.0 and o.p_one < 1.0);
    }
    const auto on = rc::one_or_two(trk::merge_track(A, p), trk::merge_track(B1, p), {}, trk::merge_model(p, kRoom1Area));
    const auto of = rc::one_or_two(trk::merge_track(A, p), trk::merge_track(B2, p), {}, trk::merge_model(p, kRoom1Area));
    CHECK(on.log_odds > of.log_odds);   // beliefs still order near above far
}

int main()
{
    part1();
    part1_round1();
    part1_round2();
    pd_sweep();
    split_zero_report();
    kappa_sweep();
    {   // cost per pair (review minor: the disc integral was ~250 µs)
        const auto p = chair_params();
        const TestInst A = inst(0.0f, 0.0f, 0.486f, 0.400f, 0.0f, 0.02f, 60), B = inst(0.70f, 0.0f, 1.092f, 0.518f, 0.0f, 0.30f, 5);
        const std::vector<Eigen::Vector2f> d{{0.02f, 0.01f}, {0.90f, 0.03f}};
        const auto t0 = std::chrono::steady_clock::now();
        double acc = 0; constexpr int N = 20000;
        for (int i = 0; i < N; ++i) acc += rc::one_or_two(trk::merge_track(A, p), trk::merge_track(B, p), d, trk::merge_model(p, kRoom1Area)).log_odds;
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
        std::printf("cost: %.2f us per pair (checksum %.1f)\n", us, acc);
    }
    finite_check();
    generic_prior();
    part2();
    std::printf(g_fail == 0 ? "ALL PASSED\n" : "%d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
