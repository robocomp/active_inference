// tracker_replay_test — the tracker tape and its replay (TR1; src/countable_tracker_cycle.h, _tape.h, _replay.h).
//
// 1. Closed loop, bit for bit. The "live" run IS the agent's cycle: trk::run_cycle (what SpecificWorker::run_instance_tracker
//    calls), with the agent's own snapshot / track / merge helpers (trk::inst_in, track_view, merge_sweep) instantiated on an
//    instance type with rc::CountableInstance's member names, in the agent's container (unordered_map); only the hooks' graph
//    side effects are replaced (a birth makes a map entry, not a node). After each cycle, the engine: a CountableBelief per
//    instance, seeded at its first association and updated on each NEW observation of its assigned slices, with a Model.ReplayDump
//    writer, as the fitter calls it; the localisation chain's variance varies per cycle and the engine is off the persistent path,
//    so the chain's share of the gate counts (review I2). Scene: two objects (one appearing late), a short-lived phantom, stale
//    repeat frames, a foreign claim, no outline for the first cycles (births held). replay_tape() must reproduce every decision
//    (births, their times and positions, assignment, candidates, merges, the hold) and every engine result bit for bit, every
//    track taken from the REPLAYED engine — and, the tape naming this build, say REPRODUCED.
// 2. Teeth. (a) one slice moved before the first birth; (b) the CODE changed after recording: a gate of the core altered (birth
//    streak, association gate, burst admission) — each must make the live-vs-tape comparison fail (review I1); (c) the chain
//    variances dropped from the tape (I2); (d) another build replaying the same tape is a COUNTERFACTUAL, never REPRODUCED (I3).
// 3. Compatibility. A slice record from an older writer decodes by name; a tape of a newer version is refused; a genuine v1 tape
//    (no build id, no chain variances) still reads and is labelled a counterfactual.
// 4. Fixture (optional): with a path argument, replay that tape (cut from a live run; tools/replay/tracker_replay.cpp) and
//    require REPRODUCED. ctest passes the committed fixture when one exists (none can yet: see task-TR1-report).
// Speed: the replay's scene seconds per wall second is printed.
// Run: ./tracker_replay_test [--keep] [TAPE.bin [DUMP_DIR]]
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <unordered_map>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "countable_tracker_replay.h"
#include "beam_fixture.h"
#include "rc_build_id.h"

using namespace rc;
namespace trk = rc::countable::trk;
namespace fs = std::filesystem;
namespace ts = rc::test;

static int g_fail = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

struct Lcg
{
    std::uint64_t s = 0x2545F4914F6CDD1Dull;
    float uniform(float a)
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return float((2.0 * (double(s >> 11) * (1.0 / 9007199254740992.0)) - 1.0) * a);
    }
};

// The test object: the nightstand of engine_golden_test / replay_test.
static constexpr float kH = 0.62f, kW = 0.51f;
static CountableBeliefParams engine_params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = kW; p.prior_footprint_std = 0.06f; p.prior_height_m = kH; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.persistent = false;   // the localisation chain enters the gate only off the persistent path (review I2 needs it to count)
    p.beam = ts::test_beam_config();
    p.layer_spread_m = {0.025f, 0.025f, 0.0f, 0.04f, 0.05f, 0.0f};
    return p;
}
static trk::CoreParams core_params()
{
    trk::CoreParams p;
    p.concept_class = "nightstand";
    p.detection_noise_m = 0.20f; p.birth_frames = 6.0f; p.birth_min_sep_m = 0.6f;
    // a measured-looking detector ACF (test fixture): correlated at the nominal 0.1 s, independent past 1 s
    p.look_acf = rc::capture::LookAcf::from_bins({0.1, 0.2, 0.5, 1.0}, {0.5, 0.3, 0.1, 0.0}, {100, 100, 100, 100}, 0.1);
    p.plaus = engine_params();
    p.birth_width_m = kW; p.birth_depth_m = kW; p.band_z0 = 0.0f; p.band_z1 = kH;
    p.admit_plausibility = 0.05f;
    p.prior_footprint_m = kW;
    p.merge_overlap = 0.05f;
    return p;
}

// One object's mask slice: its front face and top, seen from the robot at (0, −2), with noise.
static trk::SliceIn slice_of_box(int index, const Eigen::Vector2f& c, Lcg& rng, float conf)
{
    trk::SliceIn s;
    s.index = index; s.label = "nightstand"; s.confidence = conf; s.range = 2.0f + c.y(); s.support_ok = true; s.may_fit = true;
    s.frame_weight = 1.0f;
    const int g = 10;
    for (int i = 0; i < g; ++i) for (int j = 0; j < g; ++j)
    {
        s.points.emplace_back(c.x() - 0.5f * kW + kW * (i + 0.5f) / g + rng.uniform(0.004f), c.y() - 0.5f * kW + rng.uniform(0.004f),
                              kH * (j + 0.5f) / g + rng.uniform(0.004f));
        s.points.emplace_back(c.x() - 0.5f * kW + kW * (i + 0.5f) / g + rng.uniform(0.004f),
                              c.y() - 0.5f * kW + kW * (j + 0.5f) / g + rng.uniform(0.004f), kH + rng.uniform(0.004f));
    }
    Eigen::Vector3f m = Eigen::Vector3f::Zero();
    for (const auto& p : s.points) m += p;
    s.centroid = m / float(s.points.size());
    return s;
}

static CountableFrame frame_of(const trk::SliceIn& s)
{
    const CountableBeliefParams p = engine_params();
    CountableFrame f;
    f.points = s.points;
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = kH;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = f.sig2_cam;
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.sigma_pose = Eigen::Matrix3d(Eigen::Vector3d(1e-4, 1e-4, 4e-4).asDiagonal());
    f.robot_xy = Eigen::Vector2f(0.0f, -2.0f);
    f.camera_xy = f.robot_xy;
    f.mask_error_rate = 0.085;
    return f;
}

// The test's instance: the members of rc::CountableInstance the agent's cycle helpers (trk::inst_in, trk::track_view,
// trk::merge_sweep) read, under the same names — so this run exercises the agent's own snapshot / track / merge code.
struct TestInst
{
    struct Model
    {
        CountableBeliefState s;
        const CountableBeliefState& state() const { return s; }
    } model;
    std::string node_name;
    std::shared_ptr<replay::Writer> replay;
    CountableBelief ai2_belief;
    bool ai2_initialized = false;
    int matched_frames = 0;
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;
    std::vector<int> assigned_mask_idxs;
};

// The live run (see 1): the agent's cycle, trk::run_cycle, with hooks doing what the agent's do minus the graph. Returns the tape.
static std::string live_run(const fs::path& dir, int& births_out)
{
    fs::create_directories(dir);
    const std::string tape_path = (dir / "tracker_nightstand_1.bin").string();
    auto tape = trk::TapeWriter::open(tape_path);
    CHECK(tape != nullptr);
    const trk::CoreParams P = core_params();
    tape->params({"nightstand_test", 1, P, RC_BUILD_ID});

    rc::capture::SceneTime scene;
    scene.set_hardware();
    trk::CycleState st;
    std::unordered_map<std::uint64_t, TestInst> insts;   // the agent's container (iteration order matters: M9)
    std::uint64_t next_id = 100;
    int serial = 0;
    Lcg rng;
    const Eigen::Vector2f A(1.0f, 1.0f), B(-1.2f, 0.6f), phantom(2.0f, -0.5f);
    std::int64_t frame = 0;
    std::vector<trk::SliceIn> last_slices;
    births_out = 0;

    struct Hooks
    {
        std::unordered_map<std::uint64_t, TestInst>& insts;
        const trk::CoreParams& P;
        std::uint64_t& next_id;
        int& births;
        std::vector<trk::InstIn> snapshot()
        {
            std::vector<trk::InstIn> v;
            for (const auto& [id, inst] : insts) v.push_back(trk::inst_in(id, inst));
            return v;
        }
        std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>& last, float area)
        { return trk::merge_sweep(insts, last, area, P, [&](std::uint64_t, std::uint64_t drop, float) { insts.erase(drop); }); }
        std::vector<TrackView> tracks()
        {
            std::vector<TrackView> t;
            for (auto& [id, inst] : insts) { t.push_back(trk::track_view(id, inst)); inst.assigned_mask_idxs.clear(); }
            return t;
        }
        void on_hold(bool) {}
        void on_tracked(const trk::CycleIn&, const std::vector<DetectionView>& dets, const TrackerResult& res,
                        const std::vector<TrackView>& tracks)
        {
            for (int d = 0; d < int(dets.size()); ++d)
                if (res.assignment[d] >= 0)
                    if (auto it = insts.find(tracks[res.assignment[d]].id); it != insts.end())
                        it->second.assigned_mask_idxs.push_back(dets[d].slice_index);
        }
        std::vector<trk::BirthReq> pmb_births(const trk::CycleIn&, const std::vector<DetectionView>&, const TrackerResult&,
                                              const std::vector<TrackView>&) { return {}; }
        std::vector<RecallCand> recall() { return {}; }
        std::uint64_t birth(const trk::BirthDecision& d, std::size_t, const std::vector<DetectionView>&)
        {
            if (d.fate != trk::BirthFate::born) return 0;
            const std::uint64_t id = next_id++;
            TestInst t;
            t.node_name = "nightstand_" + std::to_string(id);
            t.model.s = {d.req.c.x(), d.req.c.y(), kH, kW, kW, 0.0f};
            insts.emplace(id, std::move(t));
            ++births;
            return id;
        }
    } hooks{insts, P, next_id, births_out};

    for (int k = 1; k <= 160; ++k)
    {
        const std::uint64_t stamp = 1'000'000 + 100ull * std::uint64_t(k);
        const bool repeat = k % 7 == 0;   // the compute tick outran the camera: the same packet again
        trk::CycleIn in;
        in.cycle = k; in.pkt_valid = true; in.room_id = 1;
        in.has_polygon = k > 4;           // the first cycles: no outline yet ⇒ births HELD (the WAIT)
        if (in.has_polygon) in.polygon = {{-3, -3}, {3, -3}, {3, 3}, {-3, 3}};
        in.claims.push_back({"cabinet_1", 7, {-2.4f, -2.4f, 0.8f, 0.5f, 0.0f}, 0.0f, 0.9f});
        if (repeat and not last_slices.empty()) { in.frame_id = frame; in.stamp_ms = stamp - 100; in.new_observation = false; in.slices = last_slices; }
        else
        {
            in.frame_id = ++frame; in.stamp_ms = stamp; in.new_observation = true;
            int idx = 0;
            in.slices.push_back(slice_of_box(idx++, A, rng, 0.9f));
            if (k >= 60) in.slices.push_back(slice_of_box(idx++, B, rng, 0.8f));
            if (k >= 20 and k < 23) in.slices.push_back(slice_of_box(idx++, phantom, rng, 0.6f));   // too brief to be born
            last_slices = in.slices;
        }
        scene.observe_wall(in.stamp_ms);

        trk::CycleEv rec = trk::run_cycle(st, std::move(in), P, scene, hooks, true);

        // the engine, after the tracker as in the agent's compute(): each instance fuses its assigned slices on a NEW observation
        // (the fitter's frame_id gate); the localisation chain's variance (I2) follows the robot's pose uncertainty, here a
        // made-up sawtooth so that the gate's share of it is never constant
        for (auto& [id, inst] : insts)
        {
            if (not rec.in.new_observation) continue;
            for (const int si : inst.assigned_mask_idxs)
            {
                const trk::SliceIn* s = trk::slice_of(rec.in, si);
                if (not inst.ai2_initialized)
                {
                    inst.ai2_belief = CountableBelief(inst.model.s, engine_params());
                    inst.replay = replay::Writer::open((dir / std::format("{}_1_{:04d}.bin", inst.node_name, ++serial)).string());
                    CHECK(inst.replay != nullptr);
                    inst.replay->seed(inst.node_name, inst.model.s, engine_params());
                    inst.ai2_initialized = true;
                }
                const CountableFrame f = frame_of(*s);
                inst.replay->update(k, false, f);
                const float fe = inst.ai2_belief.update(f);
                inst.replay->result(inst.ai2_belief, fe);
                ++inst.matched_frames;
                inst.model.s = inst.ai2_belief.state();
            }
            inst.chain_cov_xx = 0.004f * float(1 + k % 5);
            inst.chain_cov_yy = 0.002f * float(1 + k % 3);
        }
        tape->cycle(std::move(rec));
    }
    return tape_path;
}

namespace rc::countable::trk::testing
{
struct SliceV0 { std::int32_t index = 3; float confidence = 0.7f; float retired = 1.0f; };
template <class V> void fields(V& v, SliceV0& x) { v("index", x.index); v("confidence", x.confidence); v("retired", x.retired); }
// The v1 records (777050db): no build id, no chain variances.
struct InstInV1
{
    std::uint64_t id = 0; std::string node, dump; std::uint64_t dump_events = 0; bool initialized = false; std::int32_t matched_frames = 0;
    rc::geom::Footprint fp; Eigen::Matrix2f cov = Eigen::Matrix2f::Zero();
    static InstInV1 of(const InstIn& x) { return {x.id, x.node, x.dump, x.dump_events, x.initialized, x.matched_frames, x.fp, x.cov}; }
};
template <class V> void fields(V& v, InstInV1& x)
{
    v("id", x.id); v("node", x.node); v("dump", x.dump); v("dump_events", x.dump_events); v("initialized", x.initialized);
    v("matched_frames", x.matched_frames); v("fp", x.fp); v("cov", x.cov);
}
struct ParamsEvV1 { std::string agent; std::int64_t run = 0; CoreParams params; };
template <class V> void fields(V& v, ParamsEvV1& x) { v("agent", x.agent); v("run", x.run); v("params", x.params); }
struct CycleEvV1 { CycleIn in; SceneSnap scene; bool points_repeat = false; std::vector<InstInV1> insts; CycleOut out; };
template <class V> void fields(V& v, CycleEvV1& x)
{ v("in", x.in); v("scene", x.scene); v("points_repeat", x.points_repeat); v("insts", x.insts); v("out", x.out); }
}

// Rewrite a tape event by event (edit may change a cycle); returns false if the source cannot be read.
template <class Edit> static bool rewrite(const std::string& src, const std::string& dst, Edit&& edit)
{
    trk::TapeReader rd;
    if (not rd.open(src)) return false;
    auto w = trk::TapeWriter::open(dst);
    if (not w) return false;
    trk::TapeEvent e;
    while (rd.next(e))
    {
        if (auto* p = std::get_if<trk::ParamsEv>(&e)) { w->params(*p); continue; }
        auto& c = std::get<trk::CycleEv>(e);
        edit(c);
        w->cycle(c);
    }
    return true;
}
// Write a genuine v1 tape (the v1 records, version 1 in the header) with the same content.
static bool to_v1(const std::string& src, const std::string& dst)
{
    trk::TapeReader rd;
    if (not rd.open(src)) return false;
    std::ofstream f(dst, std::ios::binary | std::ios::trunc);
    const std::uint32_t v1 = 1;
    f.write(trk::kTapeMagic, sizeof trk::kTapeMagic);
    f.write(reinterpret_cast<const char*>(&v1), sizeof v1);
    const auto put = [&](std::uint32_t type, const std::string& payload)
    {
        const std::uint64_t len = payload.size();
        f.write(reinterpret_cast<const char*>(&type), sizeof type);
        f.write(reinterpret_cast<const char*>(&len), sizeof len);
        f.write(payload.data(), std::streamsize(len));
    };
    trk::TapeEvent e;
    while (rd.next(e))
    {
        if (auto* p = std::get_if<trk::ParamsEv>(&e)) { put(1, replay::encode(trk::testing::ParamsEvV1{p->agent, p->run, p->params})); continue; }
        const auto& c = std::get<trk::CycleEv>(e);
        trk::testing::CycleEvV1 o{c.in, c.scene, false, {}, c.out};
        for (const auto& i : c.insts) o.insts.push_back(trk::testing::InstInV1::of(i));
        put(2, replay::encode(o));
    }
    return bool(f);
}

int main(int argc, char** argv)
{
    // --keep: leave the tape and dumps in the temp dir (to replay them with tools/replay/tracker_replay, e.g. after a code change)
    const bool keep = argc > 1 and std::string(argv[1]) == "--keep";
    if (keep) { --argc; ++argv; }
    const fs::path dir = fs::temp_directory_path() / "countable_tracker_replay_test";
    fs::remove_all(dir);

    // 1. closed loop
    int births = 0;
    const std::string tape = live_run(dir, births);
    CHECK(births == 2);   // A and B; the 3-frame phantom never matures
    const auto r = trk::replay_tape(tape, dir.string(), RC_BUILD_ID);
    for (const auto& m : r.mismatches) std::printf("  %s\n", m.c_str());
    std::printf("tracker_replay_test: %d cycles, births live %d replay %d, %d tracks from the replayed engine (%d recorded), "
                "engine %d/%d results bit-identical, max fp diff %.3g cov diff %.3g; speed %.2f scene s in %.4f wall s = %.0fx real time; "
                "build %s: %s\n",
                r.cycles, r.births_live, r.births_replay, r.replayed_tracks, r.recorded_tracks, r.engine_results - r.engine_result_mismatches,
                r.engine_results, r.max_fp_diff, r.max_cov_diff, r.scene_span_s, r.wall_s, r.wall_s > 0 ? r.scene_span_s / r.wall_s : 0.0,
                r.tape_build.c_str(), r.verdict().c_str());
    CHECK(r.error.empty());
    CHECK(r.cycles == 160);
    CHECK(r.tape_version == trk::kTapeVersion);
    CHECK(r.births_live == 2 and r.births_replay == 2);
    CHECK(r.replayed_tracks > 200 and r.engine_results > 200);
    CHECK(r.reproduced() and r.verdict() == "REPRODUCED");

    // 2. teeth
    // 2a. the input: one slice of A moved 0.5 m in the cycle of the first birth
    {
        const std::string bad = (dir / "tracker_nightstand_bad.bin").string();
        bool moved = false;
        CHECK(rewrite(tape, bad, [&](trk::CycleEv& c)
        {
            if (moved or c.out.births.empty()) return;
            for (auto& pt : c.in.slices[0].points) pt.x() += 0.5f;
            c.in.slices[0].centroid.x() += 0.5f;
            moved = true;
        }));
        CHECK(moved);
        const auto rb = trk::replay_tape(bad, dir.string(), RC_BUILD_ID);
        CHECK(not rb.reproduced());
        CHECK(rb.birth_mismatches + rb.assign_mismatches + rb.cand_mismatches > 0);
        std::printf("tracker_replay_test: a moved slice is caught (%d birth, %d assignment mismatching cycles)\n", rb.birth_mismatches,
                    rb.assign_mismatches);
    }
    // 2b. the CODE (review I1): the tape was recorded before a change to a gate of the core; replaying it through the changed core
    //     must not reproduce. The change is made through the params the core reads (the replay's tweak hook), one gate at a time:
    //     the birth streak (BirthFrames), the association gate (m² and its metric fallback) and the burst admission (plausibility).
    {
        const std::pair<const char*, std::function<void(trk::CoreParams&)>> changes[] = {
            {"BirthFrames 6 -> 7", [](trk::CoreParams& p) { p.birth_frames += 1.0f; }},
            {"association gate m2 -> 1/100 of it", [](trk::CoreParams& p) { p.gate_mahalanobis *= 0.01f; p.gate_fallback_m *= 0.1f; }},
            {"admission plausibility -> 1", [](trk::CoreParams& p) { p.admit_plausibility = 1.0f; }},
        };
        for (const auto& [what, tweak] : changes)
        {
            const auto rc_ = trk::replay_tape(tape, dir.string(), RC_BUILD_ID, false, tweak);
            std::printf("tracker_replay_test: gate changed after recording (%s): %s (births %d replay %d; mismatching cycles: births %d, "
                        "assignment %d, candidates %d)\n", what, rc_.verdict().c_str(), rc_.births_live, rc_.births_replay,
                        rc_.birth_mismatches, rc_.assign_mismatches, rc_.cand_mismatches);
            CHECK(not rc_.decisions_equal() and not rc_.reproduced());
        }
    }
    // 2c. the chain variances (review I2): a tape whose instances carry no chain variance must not reproduce the live gate
    {
        const std::string nochain = (dir / "tracker_nightstand_nochain.bin").string();
        CHECK(rewrite(tape, nochain, [](trk::CycleEv& c) { for (auto& i : c.insts) i.chain_xx = i.chain_yy = 0.0f; }));
        const auto rn = trk::replay_tape(nochain, dir.string(), RC_BUILD_ID);
        std::printf("tracker_replay_test: chain variances dropped: max cov diff %.3g -> %s\n", rn.max_cov_diff, rn.verdict().c_str());
        CHECK(rn.max_cov_diff > 0.0 and not rn.reproduced());
    }

    // 2d. the build (review I3): the same tape replayed by another build is a counterfactual, even when every decision agrees
    {
        const auto ro = trk::replay_tape(tape, dir.string(), "000000000000-other");
        std::printf("tracker_replay_test: replayed by another build: %s\n", ro.verdict().c_str());
        CHECK(ro.decisions_equal() and not ro.reproduced() and ro.verdict() == "COUNTERFACTUAL, AGREES");
    }

    // 3. compatibility
    {
        trk::testing::SliceV0 old;
        const std::string bytes = replay::encode(old);
        trk::SliceIn s;
        replay::Diag d;
        CHECK(replay::decode(bytes, s, d));
        CHECK(s.index == 3 and s.confidence == 0.7f and s.residual_mass == -1.0f and s.world_fraction == 1.0f);
        CHECK(d.missing.contains("residual_mass") and d.unknown.contains("retired"));
        const std::string newer = (dir / "newer.bin").string();
        {
            std::ofstream f(newer, std::ios::binary);
            const std::uint32_t v = trk::kTapeVersion + 1;
            f.write(trk::kTapeMagic, sizeof trk::kTapeMagic);
            f.write(reinterpret_cast<const char*>(&v), sizeof v);
        }
        trk::TapeReader rd;
        CHECK(not rd.open(newer));
        // a genuine v1 tape (777050db's records: no build id, no chain variances) still reads, names no build ⇒ a counterfactual;
        // its gate lacks the chain share, so here (non-persistent engine) it also differs — the reason v2 records it
        const std::string v1 = (dir / "tracker_nightstand_v1.bin").string();
        CHECK(to_v1(tape, v1));
        const auto r1 = trk::replay_tape(v1, dir.string(), RC_BUILD_ID);
        std::printf("tracker_replay_test: v1 tape: version %u, %d cycles, build %s: %s\n", r1.tape_version, r1.cycles,
                    r1.tape_build.c_str(), r1.verdict().c_str());
        CHECK(r1.error.empty() and r1.tape_version == 1 and r1.cycles == 160 and r1.tape_build == "unknown");
        CHECK(not r1.reproduced() and r1.verdict().starts_with("COUNTERFACTUAL"));
    }

    // 4. a tape cut from a live run
    if (argc > 1)
    {
        const auto rf = trk::replay_tape(argv[1], argc > 2 ? argv[2] : "", RC_BUILD_ID);
        for (const auto& m : rf.mismatches) std::printf("  %s\n", m.c_str());
        std::printf("tracker_replay_test: fixture %s: %d cycles, births live %d replay %d, %s\n", argv[1], rf.cycles, rf.births_live,
                    rf.births_replay, (rf.verdict() + " " + rf.error).c_str());
        CHECK(rf.reproduced());
    }

    if (not keep) fs::remove_all(dir);
    else std::printf("tracker_replay_test: kept %s\n", dir.c_str());
    std::printf("tracker_replay_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
