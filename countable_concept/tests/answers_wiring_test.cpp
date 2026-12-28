// Ask when unsure, step 2 (spec 2026-12-27): a person's answer reaches the class factor, the existence step, the belief, the births and the
// merges through countable_answers.h, the code the agent and the replay share. An armchair of 1.05 x 1.00 held by the sofa's belief.
// Run: ./answers_wiring_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include "countable_answers.h"
#include "countable_existence_step.h"
#include "countable_tracker_cycle.h"

using namespace rc;
namespace trk = rc::countable::trk;
namespace ex = rc::countable::existence;
using ask::Asked;
using reported::Predicate;
static int fails = 0;
static void check(bool ok, const std::string& what) { std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str()); fails += not ok; }
namespace
{
constexpr float kInf = std::numeric_limits<float>::infinity(), kNan = std::numeric_limits<float>::quiet_NaN();
constexpr double kNats = 4.595;                                       // 99 %
const float kPi = countable::logit(0.8f);

CountableBeliefParams params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = 1.95f; p.prior_footprint_std = 0.35f; p.prior_depth_m = 0.92f; p.prior_depth_std = 0.08f;
    p.prior_height_m = 0.85f; p.prior_height_std = 0.07f; p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.volatility_infer = true; p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;
    p.persistent = true; p.class_p_label_true = 0.8f;
    p.frame_outlier_rate = 0.5f; p.frame_outlier_spread_m = 0.5f;     // as the agent runs a class without a detection table
    return p;
}
CountableFrame frame(float w, float d, float x0 = 0.0f)
{
    CountableFrame f;
    for (int i = 0; i < 14; ++i) for (int j = 0; j < 8; ++j) f.points.emplace_back(x0 - 0.5f * w + w * (i + 0.5f) / 14, -0.5f * d, 0.85f * (j + 0.5f) / 8);
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 8; ++j) f.points.emplace_back(x0 - 0.5f * w, -0.5f * d + d * (i + 0.5f) / 10, 0.85f * (j + 0.5f) / 8);
    f.R.assign(f.points.size(), 0.03f * 0.03f);
    f.z_top_obs = 0.85f;
    const auto p = params();
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std, yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy}; f.sig2_L = f.sig2_cam;
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(0.0f); f.rho_L.fill(0.0f); f.rho_chain = 0.9f; f.robot_xy = {-1.5f, -2.0f};
    return f;
}
// The members of rc::CountableInstance that the shared code reads.
struct Inst
{
    struct Model { CountableBelief* b; const CountableBeliefState& state() const { return b->state(); } };
    std::string node_name = "sofa_1";
    bool ai2_initialized = true;
    CountableBelief ai2_belief{CountableBeliefState{0.1f, 0.1f, 0.85f, 1.95f, 0.92f, 0.05f}, params()};
    ask::Answers answers;
    std::optional<countable::CarriedAnswers> carried;
    int answer_turns = 0;
    ask::BeliefHistory history;
    exist::ExistenceBelief existence{0.0f, kInf}, class_belief{kPi, kInf};
    float class_lambda = 0.0f, class_view_base = kNan, label_prior_L = kPi;
};
bool tell(Inst& in, Predicate p, const std::string& rest = "", std::uint64_t stamp = 1)
{ return countable::apply_answer(in, {p, "sofa_1" + rest}, {kNats, stamp, "sofa", params().class_shape_prior()}); }
bool near(double a, double b, double tol) { return std::abs(a - b) < tol; }

void class_answers()
{
    Inst in;
    check(not tell(in, Predicate::is_not, "#armchair") and not tell(in, Predicate::is_a) and not in.answers.any(), "class: a denial of a class not claimed, or no class named, is refused");
    check(not countable::apply_answer(in, {Predicate::is_a, "sofa_12#sofa"}, {kNats, 1, "sofa", params().class_shape_prior()}), "an answer about sofa_12 is not taken by sofa_1");
    check(tell(in, Predicate::is_a, "#sofa") and near(in.class_belief.logodds(), kPi + kNats, 1e-3), "class yes: prior + nats");
    for (int k = 0; k < 500; ++k) { countable::weigh_class(in, -20.0f, true, 0.0); in.class_lambda = -20.0f; }
    check(not in.answers.contested(Asked::cls), "500 frames of a contradicting shape from one view do not contest it");
    float L = 0.0f; int views = 0;
    while (not in.answers.contested(Asked::cls) and views < 50)
    {
        L -= 20.0f; ++views;
        const float said = countable::weigh_class(in, L, true, 1.0);
        const auto s = countable::class_factor_step({L}, {0.9f}, 0.8f, 0.0f, {}, {said});
        in.class_lambda = L;
        check(near(s[0].L_cls, kPi + kNats, 1e-3), "... and the class stays as stated while they argue");
    }
    check(views > 1 and views < 50, "several contradicting views contest it (" + std::to_string(views) + ")");
    Inst no;
    check(tell(no, Predicate::is_a, "#armchair") and not countable::class_keep(no.class_belief.logodds()), "'it is an armchair' retires the sofa");
    Inst there;   // with the object's place in the answer: the class is still what is read
    check(tell(there, Predicate::is_a, "#sofa#room_1#-2.49#3.51#0.97#1.05#1") and near(there.class_belief.logodds(), kPi + kNats, 1e-3), "class yes, with a place");
    Inst other;
    check(tell(other, Predicate::is_a, "#armchair#room_1#-2.49#3.51#0.97#1.05#1") and not countable::class_keep(other.class_belief.logodds()), "'it is an armchair', with a place, retires the sofa");
    check(not tell(there, Predicate::is_a, "#sofa#room_1#-2.49"), "half a place is refused");
    Inst no2;
    check(tell(no2, Predicate::is_not, "#sofa") and near(no2.class_belief.logodds(), kPi - kNats, 1e-3), "'it is not a sofa': prior - nats");
}
bool jitter()
{
    Inst in; tell(in, Predicate::exists);
    for (int k = 0; k < 200; ++k) countable::weigh_existence(in, k % 2, -2.0);
    return not in.answers.contested(Asked::existence);
}
void existence_answers()
{
    const std::vector<Eigen::Vector2f> poly{{-2.0f, -2.0f}, {5.0f, -2.0f}, {5.0f, 6.0f}, {-2.0f, 6.0f}};
    const auto run = [&](bool there, bool hit, int looks, bool new_cells)
    {
        Inst in;
        tell(in, there ? Predicate::exists : Predicate::not_there);
        const float L0 = in.existence.logodds(), C0 = in.class_belief.logodds();
        int r = 0; ex::ClassCells cells; const capture::LookAcf acf; bool held = true, keep = true;
        for (int k = 0; k < looks; ++k)
        {
            ex::LookIn lk;
            lk.id = 7; lk.looked = true; lk.first = k == 0; lk.dt = 0.1; lk.hit = hit; lk.pd = 0.7f; lk.pf = 0.05; lk.cell = new_cells ? k % 12 : 0; lk.m_cell = 0.8;
            lk.mean = {1.0f, 2.0f}; lk.P = 0.01f * Eigen::Matrix2f::Identity(); lk.det_mean = lk.mean;
            const auto o = ex::step(std::vector<ex::LookIn>{lk}, std::vector<ex::NodeState>{{&in.existence, &in.class_belief, &r, false, kPi, true, true}}, cells, {1e-3, 9.21, 0.01f, &acf}, poly);
            countable::weigh_existence(in, lk.cell, o[0].look_llr);
            held = held and in.existence.logodds() == L0 and in.class_belief.logodds() == C0;
            keep = o[0].keep;
        }
        return std::tuple{held, keep, in.answers.contested(Asked::existence)};
    };
    check(run(true, false, 50, false) == std::tuple{true, true, false}, "exists: 50 misses from one view: still 4.6, kept, not contested");
    check(run(true, false, 50, true) == std::tuple{true, true, true}, "exists: misses from many views contest it; it is still held");
    check(jitter() , "exists: a robot on the edge between two view cells: 200 flips count as two views, not contested");
    check(run(true, true, 50, true) == std::tuple{true, true, false}, "exists: hits do not contest it");
    check(run(false, true, 1, false) == std::tuple{true, false, false}, "not_there: removed by the occupancy rule, though a mask hits it");
}
void size_and_pose()
{
    Inst in;
    for (int k = 0; k < 5; ++k) in.ai2_belief.update(frame(1.90f, 1.00f));
    check(tell(in, Predicate::size, "#w#1.05#0.05"), "a width is taken");
    const auto s0 = in.ai2_belief.state();
    check(near(s0.w, 1.05, 0.01) and in.ai2_belief.confirmed(3), "the belief holds it (" + std::to_string(s0.w) + ")");
    check(tell(in, Predicate::pose_ok) and in.ai2_belief.confirmed(0) and in.ai2_belief.confirmed(1) and in.ai2_belief.confirmed(5), "the pose is confirmed");
    const float cx = in.ai2_belief.state().cx;
    bool moved = false;
    for (int k = 0; k < 20; ++k) { in.ai2_belief.predict(); in.ai2_belief.update(frame(1.05f, 1.00f, cx)); moved = countable::weigh_update(in, 0.1) or moved; }
    check(not moved and near(in.ai2_belief.state().cx, cx, 1e-5), "agreeing looks leave the confirmed pose alone");
    Inst twin;                                                        // nobody confirmed its place
    for (int k = 0; k < 5; ++k) twin.ai2_belief.update(frame(1.90f, 1.00f));
    tell(twin, Predicate::size, "#w#1.05#0.05");
    for (int k = 0; k < 20; ++k) { twin.ai2_belief.predict(); twin.ai2_belief.update(frame(1.05f, 1.00f, cx)); }
    const auto look = [&](Inst& i) { i.ai2_belief.predict(); i.ai2_belief.update(frame(1.05f, 1.00f, cx + 0.8f)); };
    int looks = 0;
    for (; looks < 60 and not moved; ++looks) { look(in); moved = countable::weigh_update(in, 0.0); }
    check(not moved and looks == 60, "moved by 0.8 m, seen from ONE view: it may be another object's mask, the pose is still held");
    for (looks = 0; looks < 60 and not moved; ++looks) { look(in); moved = countable::weigh_update(in, 1.0); }
    check(moved and looks > 1 and looks < 12 and not in.ai2_belief.confirmed(0) and not in.answers.has(Asked::pose), "... seen from several views: the pose is given up (view " + std::to_string(looks) + ")");
    for (int k = 0; k < 30; ++k) { look(in); look(twin); }
    const float went = in.ai2_belief.state().cx - cx, twin_went = twin.ai2_belief.state().cx - cx;
    check(went > 0.4f and went > twin_went - 0.1f and in.ai2_belief.confirmed(3) and in.answers.has(Asked::w),
          "... it follows as an object nobody was asked about does (" + std::to_string(went) + " m, the other " + std::to_string(twin_went) + "), and the width stays");

    Inst off;
    for (int k = 0; k < 5; ++k) off.ai2_belief.update(frame(1.90f, 1.00f));
    const auto a = off.ai2_belief.state(); const float v = off.ai2_belief.covariance()(0, 0);
    check(tell(off, Predicate::pose_off) and near(off.ai2_belief.state().cx, a.cx, 1e-5) and off.ai2_belief.covariance()(0, 0) > 4.0f * v and not off.ai2_belief.confirmed(0),
          "'the drawing is wrong': the means stay, the place becomes uncertain, nothing is held");

    Inst legacy; auto p = params(); p.persistent = false;
    legacy.ai2_belief = CountableBelief(CountableBeliefState{0.1f, 0.1f, 0.85f, 1.95f, 0.92f, 0.05f}, p);
    check(not tell(legacy, Predicate::size, "#w#1.05#0.05") and not tell(legacy, Predicate::pose_ok) and not legacy.answers.any(), "a belief that cannot hold a value refuses, and remembers nothing");
    check(not tell(in, Predicate::size, "#w#1,05#0.05") and not tell(in, Predicate::gone), "a malformed size and another kind of report are refused");
}
void merges()
{
    const auto sofa = [](float yaw) { Inst i; i.ai2_belief = CountableBelief(CountableBeliefState{0.1f, 0.1f, 0.85f, 1.95f, 0.92f, yaw}, params()); return i; };
    {
        Inst keep = sofa(0.05f), drop = sofa(0.10f);
        tell(drop, Predicate::size, "#w#1.05#0.05", 5); tell(drop, Predicate::is_a, "#sofa", 6);
        tell(keep, Predicate::is_a, "#armchair", 3);
        countable::take_answers(keep, countable::carried_of(drop));
        check(keep.ai2_belief.confirmed(3) and near(keep.ai2_belief.state().w, drop.ai2_belief.state().w, 1e-5), "merge: the dropped one's width is the survivor's");
        check(countable::class_keep(keep.class_belief.logodds()), "merge: the newer of two answers on the class stands");
        Inst twin = sofa(0.0f);
        countable::take_answers(keep, countable::carried_of(twin));
        check(keep.answers.has(Asked::w) and keep.ai2_belief.confirmed(3), "merge: a twin nobody was asked about takes nothing away");
    }
    {
        Inst keep = sofa(0.05f + float(M_PI_2)), drop = sofa(0.05f);
        tell(drop, Predicate::size, "#w#1.05#0.05");
        countable::take_answers(keep, countable::carried_of(drop));
        check(keep.ai2_belief.confirmed(4) and not keep.ai2_belief.confirmed(3) and keep.answers.has(Asked::d) and near(keep.ai2_belief.state().h, drop.ai2_belief.state().w, 1e-5),
              "merge: a survivor whose sides are named the other way round holds the same side");
    }
    {
        Inst keep, drop = sofa(0.05f);
        keep.ai2_initialized = false;
        tell(drop, Predicate::size, "#w#1.05#0.05"); tell(drop, Predicate::exists);
        countable::take_answers(keep, countable::carried_of(drop));
        check(near(keep.existence.logodds(), kNats, 1e-3) and not keep.ai2_belief.confirmed(3), "merge: a survivor without a belief takes what it can");
        keep.ai2_belief = CountableBelief(CountableBeliefState{0.1f, 0.1f, 0.85f, 1.95f, 0.92f, 0.05f}, params());
        keep.ai2_initialized = true;
        countable::restate(keep);
        keep.ai2_belief.update(frame(1.90f, 1.00f));
        check(keep.ai2_belief.confirmed(3) and near(keep.ai2_belief.state().w, drop.ai2_belief.state().w, 1e-5) and near(keep.existence.logodds(), kNats, 1e-3),
              "... and the rest when its belief is born; the first update does not overwrite it");
    }
}
// A cycle of the tracker with one or two detections; births counted by place.
struct Hooks
{
    const trk::CoreParams& P;
    std::vector<trk::Denial> denials;
    int at_origin = 0, away = 0;
    std::vector<trk::InstIn> snapshot() { return {}; }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>&, float) { return {}; }
    std::vector<TrackView> tracks() { return {}; }
    void on_hold(bool) {}
    void on_tracked(const trk::CycleIn&, const std::vector<DetectionView>&, const TrackerResult&, const std::vector<TrackView>&) {}
    std::vector<trk::BirthReq> pmb_births(const trk::CycleIn&, const std::vector<DetectionView>&, const TrackerResult&, const std::vector<TrackView>&) { return {}; }
    std::vector<RecallCand> recall() { return {}; }
    std::uint64_t birth(const trk::BirthDecision& d, std::size_t, const std::vector<DetectionView>&)
    { ++fates[int(d.fate)]; if (d.fate == trk::BirthFate::born) ++(d.req.c.x() < 1.0f ? at_origin : away); return 0; }
    std::map<int, int> fates;
    bool denied(const DetectionView& d, std::span<const Eigen::Vector2f> look, const MergeModel& mm) const { return trk::is_denied(denials, "room_1", d, look, mm, P); }
};
void denials()
{
    trk::CoreParams P;
    P.concept_class = "sofa"; P.detection_noise_m = 0.35f; P.prior_footprint_m = 1.95f; P.prior_depth_m = 0.92f; P.birth_frames = 3.0f;
    P.merge_overlap = 0.05f; P.merge_clutter_rate = 0.01f; P.merge_split_prob = 0.0178f; P.plaus.prior_footprint_std = 0.35f; P.plaus.prior_depth_std = 0.08f;
    P.look_acf = capture::LookAcf::from_bins({0.1, 0.2, 0.5, 1.0}, {0.5, 0.3, 0.1, 0.0}, {100, 100, 100, 100}, 0.1);   // as tracker_replay_test
    P.birth_width_m = 1.95f; P.birth_depth_m = 0.92f; P.band_z1 = 0.85f;
    const auto run = [&](const std::string& denied_room)
    {
        Hooks h{P, {}};
        if (not denied_room.empty())
        {
            MergeTrack n; n.mu = {0.0f, 0.0f}; n.P = Eigen::Matrix2f::Identity() * 0.0009f;
            n.w = 1.9f; n.h = 0.9f; n.w_var = n.h_var = 0.004f; n.yaw_var = 0.01f;
            h.denials.push_back({denied_room, n});
        }
        capture::SceneTime scene; scene.set_hardware();
        trk::CycleState st;
        for (int k = 0; k < 200; ++k)
        {
            trk::CycleIn in;
            in.cycle = k + 1; in.pkt_valid = true; in.new_observation = true; in.frame_id = k + 1; in.stamp_ms = 1'000'000 + 100 * k;
            in.has_polygon = in.recall_known = true; in.polygon = {{-5, -5}, {5, -5}, {5, 5}, {-5, 5}};
            for (int i = 0; i < 2; ++i)
            {
                trk::SliceIn s;
                s.index = i; s.label = "sofa"; s.confidence = 0.9f; s.range = 3.0f; s.support_ok = s.may_fit = true; s.frame_weight = 1.0f;
                const float x = i ? 2.5f : 0.05f;
                for (int a = 0; a < 12; ++a) for (int b = 0; b < 8; ++b)
                {   // the front face and the top
                    s.points.emplace_back(x - 0.975f + 1.95f * (a + 0.5f) / 12, -0.46f, 0.85f * (b + 0.5f) / 8);
                    s.points.emplace_back(x - 0.975f + 1.95f * (a + 0.5f) / 12, -0.46f + 0.92f * (b + 0.5f) / 8, 0.85f);
                }
                s.centroid = {x, -0.23f, 0.64f};
                in.slices.push_back(s);
            }
            scene.observe_wall(in.stamp_ms);
            trk::run_cycle(st, std::move(in), P, scene, h, true);
        }
        for (const auto& [f, n] : h.fates) std::printf("  fate %d: %d\n", f, n);
        return std::pair{h.at_origin, h.away};
    };
    const auto none = run(""), here = run("room_1"), elsewhere = run("room_2");
    std::printf("births at the place / 2.5 m away: no denial %d/%d, denied %d/%d, denied in another room %d/%d\n", none.first, none.second, here.first, here.second, elsewhere.first, elsewhere.second);
    check(none.first > 0 and none.second > 0, "both objects are born when nobody denied anything");
    check(here.first == 0 and here.second > 0, "200 cycles of the denied object's mask give no birth; the one 2.5 m away is born");
    check(elsewhere == none, "a denial holds in its own room only");
}
}

int main()
{
    class_answers(); existence_answers(); size_and_pose(); merges(); denials();
    return fails ? 1 : 0;
}
