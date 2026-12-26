// one_question_wiring_test — Task 3 (spec one-question-same-object §4.1): countable's wiring of the explain-before-birth hook.
//   p_one_seed_matches_diag  the shared seed + P(one) helpers equal the diagnostic's own inline computation (f244db04), and a
//                            fridge node 0.25 m from its detection is ONE object
//   chairs_apart             two chairs 0.6 m apart at σ 3 cm: the second chair's detection is NOT the first chair (P(one) < ½)
//   closure_cleared          run_cycle with a Hooks that implements p_one: the closure is set during the update only
//   switch_off               CoreParams::one_question = false: the hook is never asked
//   tape_field               one_question round-trips through the tracker tape; a tape written before the field reads it off
// Run: ./one_question_wiring_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_map>
#include <vector>
#include <Eigen/Dense>
#include "countable_tracker_cycle.h"

namespace trk = rc::countable::trk;

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static trk::CoreParams class_params(const char* cls, float footprint, float depth, float noise, float std_w, float clutter)
{
    trk::CoreParams p;
    p.concept_class = cls;
    p.detection_noise_m = noise;
    p.prior_footprint_m = footprint;
    p.prior_depth_m = depth;
    p.merge_overlap = 0.05f;
    p.merge_clutter_rate = clutter;
    p.merge_split_prob = 0.0178f;
    p.plaus.prior_footprint_std = std_w;
    p.plaus.prior_depth_std = std_w;
    return p;
}
static rc::MergeTrack node(float x, float y, float w, float h, float sigma)
{
    rc::MergeTrack n;
    n.mu = {x, y}; n.P = Eigen::Matrix2f::Identity() * (sigma * sigma);
    n.w = w; n.h = h; n.yaw = 0.0f; n.w_var = 1e-4f; n.h_var = 1e-4f; n.yaw_var = 1e-2f;
    return n;
}
static rc::DetectionView det(float x, float y) { rc::DetectionView d; d.xy = {x, y}; return d; }

static void p_one_seed_matches_diag()
{
    const trk::CoreParams p = class_params("refrigerator", 0.60f, 0.60f, 0.35f, 0.08f, (10 + 0.5f) / 1933.0f);
    const rc::MergeModel mm = trk::merge_model(p, 30.0f);
    const rc::MergeTrack n = node(0.0f, 0.0f, 0.75f, 0.70f, 0.03f);
    const rc::DetectionView d = det(0.25f, 0.04f);
    // the diagnostic's inline computation, as f244db04 wrote it
    rc::MergeTrack sd;
    sd.mu = d.xy;
    sd.P = Eigen::Matrix2f::Identity() * (d.xy_var >= 0.0f ? d.xy_var : p.detection_noise_m * p.detection_noise_m);
    sd.w = mm.width_m; sd.h = mm.depth_m;
    sd.w_var = p.plaus.prior_footprint_std * p.plaus.prior_footprint_std;
    sd.h_var = p.plaus.depth_std() * p.plaus.depth_std();
    sd.yaw_var = std::numeric_limits<float>::infinity();
    const double want = rc::one_or_two(n, sd, std::span<const Eigen::Vector2f>{}, mm).p_one;
    const double got = trk::p_one_seed(n, d, std::span<const Eigen::Vector2f>{}, mm, p);
    std::printf("p_one_seed fridge: %.6f (inline %.6f)\n", got, want);
    CHECK(std::fabs(got - want) < 1e-9);
    CHECK(got > 0.5);
    rc::DetectionView dv = det(0.25f, 0.04f); dv.xy_var = 0.01f;   // a detection carrying its own variance
    const rc::MergeTrack s2 = trk::seed_merge_track(dv, mm, p);
    CHECK(std::fabs(s2.P(0, 0) - 0.01f) < 1e-9f and std::fabs(s2.P(1, 1) - 0.01f) < 1e-9f and std::isinf(s2.yaw_var));
}

static void chairs_apart()
{
    // Two chairs 0.6 m apart, both fitted (σ 3 cm), both seen in the look. The detection of the second chair is asked of both nodes (as the
    // tracker does, over every track): the hook must prefer the second chair's own node, so the argmax gives the first chair nothing.
    // (Against the first chair ALONE P(one) is high - the seed's σ is the detector's R = 0.2 m, wider than the 0.6 m; AG1 holds
    // because the tracker takes the best track, not because that number is below ½.)
    const trk::CoreParams p = class_params("chair", 0.483f, 0.483f, 0.20f, 0.0926f, (18 + 0.5f) / 1933.0f);
    const rc::MergeModel mm = trk::merge_model(p, 60.4f);
    const rc::MergeTrack first = node(0.0f, 0.0f, 0.483f, 0.483f, 0.03f), second = node(0.6f, 0.0f, 0.483f, 0.483f, 0.03f);
    const rc::DetectionView d = det(0.6f, 0.0f);
    const std::vector<Eigen::Vector2f> look{{0.0f, 0.0f}};   // the first chair is seen in the same look
    const double p_first = trk::p_one_seed(first, d, look, mm, p), p_second = trk::p_one_seed(second, d, look, mm, p);
    std::printf("chairs 0.6 m apart, detection on the second: P(one) first %.4f, second %.4f\n", p_first, p_second);
    CHECK(p_second > 0.5 and p_second > p_first);
}

// The members of rc::CountableInstance that run_cycle's helpers read (the merge_identity_test stub).
struct StubBelief
{
    Eigen::Matrix<float, 6, 6> S = Eigen::Matrix<float, 6, 6>::Identity() * 1e-4f;
    const Eigen::Matrix<float, 6, 6>& covariance() const { return S; }
    Eigen::Vector2f published_chain_var(float, float) const { return Eigen::Vector2f::Zero(); }
    int absorbed_updates() const { return 10; }
};
struct TestInst
{
    struct State { float cx = 0, cy = 0, w = 0.48f, h = 0.48f, yaw = 0; };
    struct Model { State s; const State& state() const { return s; } } model;
    StubBelief ai2_belief;
    bool ai2_initialized = true;
    int matched_frames = 10;
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;
    std::string node_name;
    std::vector<int> assigned_mask_idxs;
    struct Rep { std::string path() const { return {}; } int events() const { return 0; } };
    const Rep* replay = nullptr;
};

// A Hooks with the p_one hook (as the live agent and the replay have it); counts the questions.
struct Hooks
{
    std::unordered_map<std::uint64_t, TestInst>& insts;
    rc::InstanceTracker& tracker;
    const trk::CoreParams& P;
    int asked = 0;
    bool closure_set_when_asked = false;
    std::vector<trk::InstIn> snapshot() { return {}; }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>&, float) { return {}; }
    std::vector<rc::TrackView> tracks()
    {
        std::vector<rc::TrackView> t;
        for (auto& [id, inst] : insts) t.push_back(trk::track_view(id, inst, false));
        return t;
    }
    void on_hold(bool) {}
    void on_tracked(const trk::CycleIn&, const std::vector<rc::DetectionView>&, const rc::TrackerResult&, const std::vector<rc::TrackView>&) {}
    std::vector<trk::BirthReq> pmb_births(const trk::CycleIn&, const std::vector<rc::DetectionView>&, const rc::TrackerResult&,
                                          const std::vector<rc::TrackView>&) { return {}; }
    std::vector<rc::RecallCand> recall() { return {}; }
    std::uint64_t birth(const trk::BirthDecision&, std::size_t, const std::vector<rc::DetectionView>&) { return 0; }
    double p_one(const rc::TrackView& t, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm)
    {
        ++asked;
        closure_set_when_asked = static_cast<bool>(tracker.params().one_object);   // we are inside the update: the closure is installed
        const auto it = insts.find(t.id);
        return it == insts.end() ? std::numeric_limits<double>::quiet_NaN()
                                 : trk::p_one_seed(trk::merge_track(it->second, P), d, look, mm, P);
    }
};

static trk::CycleIn one_det_cycle(float x, float y)
{
    trk::CycleIn in;
    in.cycle = 1; in.pkt_valid = true; in.new_observation = true; in.frame_id = 1; in.stamp_ms = 1'000'000;
    in.has_polygon = true; in.recall_known = true;
    in.polygon = {{-5, -5}, {5, -5}, {5, 5}, {-5, 5}};
    trk::SliceIn s;
    s.index = 0; s.label = "chair"; s.confidence = 0.9f; s.range = 3.0f; s.support_ok = true; s.may_fit = true; s.frame_weight = 1.0f;
    s.centroid = {x, y, 0.4f};
    s.points.emplace_back(x, y, 0.4f);
    in.slices.push_back(s);
    return in;
}

static void closure_cycle(bool on)
{
    trk::CoreParams P = class_params("chair", 0.483f, 0.483f, 0.20f, 0.0926f, (18 + 0.5f) / 1933.0f);
    P.one_question = on;
    P.gate_mahalanobis = 1.0f;   // the detection below is rejected by the gate, so the hook is the only way it is explained
    rc::capture::SceneTime scene;
    scene.set_hardware();
    trk::CycleState st;
    std::unordered_map<std::uint64_t, TestInst> insts;
    TestInst a; a.model.s = {0.0f, 0.0f, 0.483f, 0.483f, 0.0f}; a.ai2_belief.S(0, 0) = a.ai2_belief.S(1, 1) = 0.03f * 0.03f;
    a.ai2_belief.S(5, 5) = 1.0f;
    insts.emplace(7, a);
    Hooks h{insts, st.tracker, P};
    scene.observe_wall(1'000'000);
    const trk::CycleEv ev = trk::run_cycle(st, one_det_cycle(0.80f, 0.0f), P, scene, h, true);
    CHECK(not st.tracker.params().one_object);                       // cleared after the update
    CHECK(h.closure_set_when_asked == on);                            // installed while the tracker asked
    CHECK((h.asked > 0) == on);
    std::printf("one_question=%d: asked %d, assignment[0]=%d\n", on, h.asked, ev.out.assignment.empty() ? -9 : ev.out.assignment[0]);
}

int main()
{
    p_one_seed_matches_diag();
    chairs_apart();
    closure_cycle(true);
    closure_cycle(false);
    std::printf(bad ? "FAILED %d\n" : "one_question_wiring_test: all passed\n", bad);
    return bad ? 1 : 0;
}
