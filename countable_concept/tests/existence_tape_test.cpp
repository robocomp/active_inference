// existence_tape_test — the Fable step 1 instrument (2026-12-20): the existence step on the tracker tape (ExistEv) and its replay.
//
// A "live" run is emulated the way CountableExistence::update_and_remove runs pass 2: ex::step on the nodes' carried state, the
// FrameRecord filled as the agent fills it (state before, after, removals), a removed node gone from later frames. Two nodes: a real
// one (every look a hit) and a phantom 0.6 m away (every look a miss), P_D 0.8. The tape is written with TapeWriter and replayed
// with replay_tape. Checks:
//   (a) reproduction: every frame and look replayed, removals live = replay, no value mismatch, no state drift; the phantom is
//       removed and the real node kept, in both;
//   (b) teeth, values: one recorded L after altered ⇒ a value mismatch, the removals still agree;
//   (c) teeth, decisions: the real node's recorded outcome flipped to misses on one frame of the INPUTS while the live result stays
//       ⇒ the replay's state departs from the live one (value mismatch or drift) and the verdict is not equal;
//   (d) an older tape (no ExistEv) replays with ex_frames 0.
// Run: ./existence_tape_test
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "countable_tracker_replay.h"
#include "rc_build_id.h"

namespace ex  = rc::countable::existence;
namespace trk = rc::countable::trk;

static int fails = 0;
static void check(bool ok, const std::string& what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (not ok) ++fails;
}

struct LiveNode { std::uint64_t id; std::string name; Eigen::Vector2f x; bool real; rc::exist::ExistenceBelief occ, cls; int run = 0; bool alive = true; };

// The emulated live run: K frames, one FrameRecord each.
static std::vector<ex::FrameRecord> live_run(int K)
{
    constexpr float kInf = std::numeric_limits<float>::infinity();
    // the class factor starts at the label prior logit(π_cls) as the agent's does (π = 0.9 here; at 0 the product could never reach ½)
    const float Lcls = std::log(0.9f / 0.1f);
    std::vector<LiveNode> nodes{{1, "sofa_1", {1.0f, 2.0f}, true, rc::exist::ExistenceBelief(0.0f, kInf), rc::exist::ExistenceBelief(Lcls, kInf)},
                                {2, "sofa_2", {1.6f, 2.0f}, false, rc::exist::ExistenceBelief(0.0f, kInf), rc::exist::ExistenceBelief(Lcls, kInf)}};
    ex::ClassCells cells;
    const rc::capture::LookAcf acf;   // invalid ⇒ ρ = 0 (the CoreParams default the tape carries)
    const std::vector<Eigen::Vector2f> poly{{-2.0f, -2.0f}, {5.0f, -2.0f}, {5.0f, 6.0f}, {-2.0f, 6.0f}};
    std::vector<ex::FrameRecord> out;
    for (int k = 0; k < K; ++k)
    {
        ex::FrameRecord rec;
        rec.stamp_ms = 1000 + 100 * std::uint64_t(k);
        rec.hazard = 1e-6; rec.gate_chi2 = 9.21; rec.R2 = 0.01f; rec.poly = poly;
        std::vector<ex::NodeState> st;
        std::vector<LiveNode*> live;
        for (auto& n : nodes)
        {
            if (not n.alive) continue;
            ex::LookIn lk;
            lk.id = n.id; lk.node = n.name;
            lk.looked = true; lk.first = k == 0; lk.dt = k == 0 ? -1.0 : 0.1;
            lk.hit = n.real;
            lk.pd = 0.8f; lk.pf = 1e-3; lk.cell = 0; lk.m_cell = 0.8;
            lk.mean = n.x; lk.P = 0.01f * Eigen::Matrix2f::Identity(); lk.det_mean = n.x;
            rec.looks.push_back(lk);
            rec.nodes.push_back({n.occ.logodds(), n.cls.logodds(), n.run, false, Lcls});
            st.push_back({&n.occ, &n.cls, &n.run, false, Lcls});
            live.push_back(&n);
        }
        const auto res = ex::step(rec.looks, st, cells, {rec.hazard, rec.gate_chi2, rec.R2, &acf}, poly);
        for (std::size_t i = 0; i < live.size(); ++i)
        {
            auto& nr = rec.nodes[i];
            nr.L_occ1 = live[i]->occ.logodds(); nr.L_cls1 = live[i]->cls.logodds();
            nr.in_room = res[i].in_room; nr.p_room = res[i].p_room; nr.keep = res[i].keep;
            if (std::getenv("ETT_DEBUG"))
                std::printf("frame %d node %s hit %d L0 %.3f L %.3f own %.3f absent_q %.3g pd_cell %.3f in_room %.2f keep %d\n", k,
                            live[i]->name.c_str(), int(rec.looks[i].hit), res[i].L0, res[i].L, res[i].own, res[i].absent_q, res[i].pd_cell,
                            res[i].in_room, int(res[i].keep));
            if (not res[i].keep) { rec.removed.push_back(live[i]->id); live[i]->alive = false; }
        }
        out.push_back(std::move(rec));
    }
    return out;
}

static std::string write_tape(const std::filesystem::path& p, const std::vector<ex::FrameRecord>& frames)
{
    auto w = trk::TapeWriter::open(p.string());
    if (not w) return {};
    trk::CoreParams cp;
    cp.concept_class = "sofa";
    w->params({"existence_tape_test", 1, cp, RC_BUILD_ID});
    for (const auto& f : frames) w->exist({f});
    return p.string();
}

int main()
{
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "existence_tape_test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const int K = 12;
    const auto frames = live_run(K);
    int live_removed = 0;
    bool phantom_removed = false, real_removed = false;
    for (const auto& f : frames)
        for (const auto id : f.removed) { ++live_removed; phantom_removed |= id == 2; real_removed |= id == 1; }
    check(phantom_removed and not real_removed, "live emulation: the phantom is removed, the real node kept");

    // (a) reproduction
    {
        const auto t = write_tape(dir / "a.bin", frames);
        const auto r = trk::replay_tape(t, dir.string(), RC_BUILD_ID);
        check(r.error.empty(), "(a) the tape replays without error: " + r.error);
        check(r.ex_frames == K, std::format("(a) every existence frame replayed ({} of {})", r.ex_frames, K));
        check(r.ex_removals_live == live_removed and r.ex_removals_replay == live_removed and r.ex_removal_mismatches == 0,
              std::format("(a) removals live {} replay {} differing {}", r.ex_removals_live, r.ex_removals_replay, r.ex_removal_mismatches));
        check(r.ex_value_mismatches == 0 and r.ex_state_drift == 0,
              std::format("(a) L bit for bit: value mismatches {}, drift {}", r.ex_value_mismatches, r.ex_state_drift));
        check(r.decisions_equal(), "(a) the verdict counts the existence step as equal");
    }
    // (b) a recorded value altered
    {
        auto f = frames;
        f[K / 2].nodes[0].L_occ1 += 0.5f;
        const auto r = trk::replay_tape(write_tape(dir / "b.bin", f), dir.string(), RC_BUILD_ID);
        check(r.ex_value_mismatches >= 1 and r.ex_removal_mismatches == 0,
              std::format("(b) teeth, values: mismatches {} (removals differing {})", r.ex_value_mismatches, r.ex_removal_mismatches));
        check(not r.decisions_equal(), "(b) the verdict is not equal");
    }
    // (c) a recorded input altered: the real node's outcome on frame 1 is a miss in the inputs (the live result stays)
    {
        auto f = frames;
        f[1].looks[0].hit = false;
        const auto r = trk::replay_tape(write_tape(dir / "c.bin", f), dir.string(), RC_BUILD_ID);
        check(r.ex_value_mismatches + r.ex_state_drift >= 1,
              std::format("(c) teeth, inputs: value mismatches {}, drift {}", r.ex_value_mismatches, r.ex_state_drift));
        check(not r.decisions_equal(), "(c) the verdict is not equal");
    }
    // (d) a tape with no existence event
    {
        const auto r = trk::replay_tape(write_tape(dir / "d.bin", {}), dir.string(), RC_BUILD_ID);
        check(r.error.empty() and r.ex_frames == 0 and r.ex_removals_replay == 0, "(d) an older tape: no existence replayed");
    }
    // (e) the keep rule reads OCCUPANCY (owner 12-20): a newborn with the class prior 0.8, looked at but out of view (P_D 0: no
    // evidence), stays at L_occ 0 and is KEPT; under the product rule it sat at 0.4 and was deleted.
    {
        constexpr float kInf = std::numeric_limits<float>::infinity();
        const float L8 = std::log(0.8f / 0.2f);
        rc::exist::ExistenceBelief occ(0.0f, kInf), cls(L8, kInf);
        int run = 0;
        ex::ClassCells cells;
        ex::LookIn lk;
        lk.id = 7; lk.looked = true; lk.first = true; lk.pd = 0.0f; lk.cell = 0; lk.m_cell = 0.8;
        lk.mean = {1.0f, 2.0f}; lk.P = 0.01f * Eigen::Matrix2f::Identity(); lk.det_mean = lk.mean;
        const std::vector<ex::LookIn> looks{lk};
        const std::vector<ex::NodeState> st{{&occ, &cls, &run, false, L8}};
        const rc::capture::LookAcf acf;
        const auto res = ex::step(looks, st, cells, {1e-6, 9.21, 0.01f, &acf}, {{-2.0f, -2.0f}, {5.0f, -2.0f}, {5.0f, 6.0f}, {-2.0f, 6.0f}});
        check(res[0].keep and std::abs(res[0].p_room - 0.5f) < 1e-6f,
              std::format("(e) newborn, class prior 0.8, no evidence: kept at p_occ·in-room {:.3f} (product would be {:.3f})", res[0].p_room,
                          0.5f * 0.8f));
    }
    {   // RhoAndPredictColumns: step exposes rho, the run state it used, and L after the predict
        constexpr float kInf = std::numeric_limits<float>::infinity();
        const float L8 = std::log(0.8f / 0.2f);
        rc::exist::ExistenceBelief occ(0.0f, kInf), cls(L8, kInf);
        int run = 0;
        ex::ClassCells cells;
        rc::capture::LookAcf acf;
        acf.t_s = {0.0, 1.0}; acf.r = {1.0, 0.5}; acf.r_inf = 0.5;
        const double hazard = 1e-3;
        const std::vector<ex::NodeState> st{{&occ, &cls, &run, false, L8}};
        const std::vector<Eigen::Vector2f> poly{{-2.0f, -2.0f}, {5.0f, -2.0f}, {5.0f, 6.0f}, {-2.0f, 6.0f}};
        ex::LookIn lk;
        lk.id = 7; lk.looked = true; lk.first = true; lk.hit = true; lk.pd = 0.7f; lk.pf = 0.05; lk.cell = 0; lk.m_cell = 0.8; lk.dt = 0.0;
        lk.mean = {1.0f, 2.0f}; lk.P = 0.01f * Eigen::Matrix2f::Identity(); lk.det_mean = lk.mean;
        const auto r1 = ex::step(std::vector<ex::LookIn>{lk}, st, cells, {hazard, 9.21, 0.01f, &acf}, poly);
        check(r1[0].rho == 0.0 and r1[0].run0 == 0 and r1[0].L_pred == r1[0].L0, "RhoAndPredictColumns: first look rho 0, run0 0, L_pred = L0");
        const int run_after1 = run;
        check(run_after1 == 1, "RhoAndPredictColumns: look 1 leaves a nonzero run state (discriminating setup)");
        ex::ClassCells cells_before = cells;
        lk.first = false; lk.hit = false; lk.dt = 0.1;
        const auto r2 = ex::step(std::vector<ex::LookIn>{lk}, st, cells, {hazard, 9.21, 0.01f, &acf}, poly);
        const double rho = acf(0.1);
        const auto absent = ex::absent_chain(lk.pf, rho, ex::Chain{});
        const double lr = ex::look_log_lr_assoc(false, lk.pd, lk.m_cell, r2[0].own, absent, run_after1, rho, cells_before[0]);
        check(r2[0].rho == rho and r2[0].run0 == run_after1, "RhoAndPredictColumns: second look rho = acf(dt), run0 = state left by look 1");
        check(r2[0].L_pred == ex::predict(r2[0].L0, hazard, 0.1), "RhoAndPredictColumns: L_pred = predict(L0)");
        check(std::abs((r2[0].L - r2[0].L_pred) - lr) < 1e-6 /* L is stored in a float belief */, std::format("RhoAndPredictColumns: L - L_pred = look LR ({:.6g} vs {:.6g})", r2[0].L - r2[0].L_pred, lr));
    }
    fs::remove_all(dir);
    std::printf("%s (%d failure%s)\n", fails == 0 ? "ALL PASS" : "FAILED", fails, fails == 1 ? "" : "s");
    return fails == 0 ? 0 : 1;
}
