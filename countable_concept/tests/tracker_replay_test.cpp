// tracker_replay_test — the tracker tape and its replay (TR1; src/countable_tracker_tape.h, src/countable_tracker_replay.h).
//
// 1. Closed loop, bit for bit. A "live" run drives the agent's lifecycle sequence (run_instance_tracker's order: instances
//    snapshot → merge sweep → tracks → build_detections → InstanceTracker → bank → decide_births → nodes; then the engine: a
//    persistent CountableBelief per instance, seeded at its first association and updated on each NEW observation of its
//    assigned slices, with a Model.ReplayDump writer, exactly as the fitter calls it) over a synthetic scene: two objects (one
//    appearing late), a short-lived phantom, stale repeat frames, a foreign claim. It writes the tracker tape and the dumps.
//    replay_tape() must reproduce every decision (births, their times and positions, assignment, candidates, merges) and every
//    engine result bit for bit, with every track taken from the REPLAYED engine.
// 2. Teeth. The same tape with ONE slice moved before the first birth must NOT reproduce (the replay compares, it does not echo).
// 3. Compatibility. A slice record from an older writer (a field missing, an unknown one present) decodes by name with the
//    default kept and both reported; a tape of a newer version is refused.
// 4. Fixture (optional): with a path argument, replay that tape (cut from a live run; tools/replay/tracker_replay.cpp) and
//    require REPRODUCED. ctest passes the committed fixture when one exists (none can yet: see task-TR1-report).
// Speed: the replay's scene seconds per wall second is printed.
// Run: ./tracker_replay_test [TAPE.bin [DUMP_DIR]]
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "countable_tracker_replay.h"
#include "beam_fixture.h"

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
    p.persistent = true;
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
    s.admissible = true;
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

struct LiveInst
{
    std::string node;
    CountableBelief b;
    std::shared_ptr<replay::Writer> w;
    bool init = false;
    int matched = 0;
    geom::Footprint fp;
};

// The live run (see 1). Returns the tape path; births/assignments go to the tape.
static std::string live_run(const fs::path& dir, int& births_out)
{
    fs::create_directories(dir);
    const std::string tape_path = (dir / "tracker_nightstand_1.bin").string();
    auto tape = trk::TapeWriter::open(tape_path);
    CHECK(tape != nullptr);
    const trk::CoreParams P = core_params();
    tape->params({"nightstand_test", 1, P});

    rc::capture::SceneTime scene;
    scene.set_hardware();
    InstanceTracker tracker;
    BirthFragment frag;
    std::map<std::uint64_t, LiveInst> insts;
    std::vector<Eigen::Vector2f> last_dets_xy;
    std::uint64_t next_id = 100;
    int serial = 0;
    Lcg rng;
    const Eigen::Vector2f A(1.0f, 1.0f), B(-1.2f, 0.6f), phantom(2.0f, -0.5f);
    std::int64_t frame = 0;
    std::vector<trk::SliceIn> last_slices;
    births_out = 0;

    for (int k = 1; k <= 160; ++k)
    {
        const std::uint64_t stamp = 1'000'000 + 100ull * std::uint64_t(k);
        const bool repeat = k % 7 == 0;   // the compute tick outran the camera: the same packet again
        trk::CycleIn in;
        in.cycle = k; in.pkt_valid = true; in.room_id = 1; in.has_polygon = true;
        in.polygon = {{-3, -3}, {3, -3}, {3, 3}, {-3, 3}};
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

        trk::CycleEv ev;
        for (const auto& [id, li] : insts)
            ev.insts.push_back({id, li.node, li.w ? li.w->path() : std::string{}, li.w ? li.w->events() : 0, li.init, li.matched, li.fp,
                                li.init ? trk::track_cov(li.b, 0.0f, 0.0f) : Eigen::Matrix2f::Zero()});
        track::merge_overlapping_sweep(insts,
            [&](const LiveInst& a, const LiveInst& b) { return trk::merge_decide(a.fp, b.fp, P.merge_overlap); },
            [&](const LiveInst& in2) { return merge_keep_key({in2.fp.cx, in2.fp.cy}, in2.init ? trk::track_cov(in2.b, 0.0f, 0.0f)
                                                                                                : Eigen::Matrix2f::Zero(),
                                                             last_dets_xy, P.detection_noise_m, in2.matched); },
            [&](std::uint64_t keep, std::uint64_t drop, auto&, const auto&, float)
            { ev.out.merge_keep.push_back(keep); ev.out.merge_drop.push_back(drop); insts.erase(drop); });

        std::vector<TrackView> tracks;
        for (const auto& [id, li] : insts)
        {
            TrackView t; t.id = id; t.xy = {li.fp.cx, li.fp.cy};
            if (li.init) { t.cov = trk::track_cov(li.b, 0.0f, 0.0f); t.has_cov = true; }
            tracks.push_back(t);
        }
        tracker.set_params(trk::tracker_params(P, &scene));
        const auto dets = trk::build_detections(in, P, true);
        last_dets_xy.clear();
        for (const auto& d : dets) last_dets_xy.push_back(d.xy);
        const auto res = tracker.update(tracks, dets, not in.has_polygon);
        trk::bank_observation(frag, in, dets, res, P);
        std::vector<trk::BirthReq> reqs;
        for (std::size_t j = 0; j < res.births.size(); ++j)
            reqs.push_back({res.births[j], trk::slice_of(in, dets[res.births[j]].slice_index)->centroid, false, res.birth_cand_ids[j]});
        std::vector<RecallCand> recall;
        const auto dec = trk::decide_births(frag, reqs, in.polygon, in.has_polygon, recall, P);
        for (const auto& d : dec)
        {
            auto rec = trk::BirthRec::of(d);
            if (d.fate == trk::BirthFate::born)
            {
                rec.new_id = next_id++;
                LiveInst li;
                li.node = "nightstand_" + std::to_string(rec.new_id);
                li.fp = {d.req.c.x(), d.req.c.y(), kW, kW, 0.0f};
                insts.emplace(rec.new_id, std::move(li));
                ++births_out;
            }
            ev.out.births.push_back(rec);
        }
        // the engine: each instance fuses its assigned slices on a NEW observation (the fitter's frame_id gate)
        for (int d = 0; d < int(dets.size()); ++d)
        {
            if (res.assignment[d] < 0 or not in.new_observation) continue;
            auto& li = insts.at(tracks[res.assignment[d]].id);
            const trk::SliceIn* s = trk::slice_of(in, dets[d].slice_index);
            if (not li.init)
            {
                const CountableBeliefState s0{li.fp.cx, li.fp.cy, kH, kW, kW, 0.0f};
                li.b = CountableBelief(s0, engine_params());
                li.w = replay::Writer::open((dir / std::format("{}_1_{:04d}.bin", li.node, ++serial)).string());
                CHECK(li.w != nullptr);
                li.w->seed(li.node, s0, engine_params());
                li.init = true;
            }
            const CountableFrame f = frame_of(*s);
            li.w->update(k, false, f);
            const float fe = li.b.update(f);
            li.w->result(li.b, fe);
            ++li.matched;
            const auto& st = li.b.state();
            li.fp = {st.cx, st.cy, st.w, st.h, st.yaw};
        }
        for (const auto& t : tracks) ev.out.track_ids.push_back(t.id);
        ev.out.assignment.assign(res.assignment.begin(), res.assignment.end());
        ev.out.cand_of_det = res.cand_of_det;
        ev.out.hold = not in.has_polygon;
        ev.in = std::move(in);
        ev.scene = trk::SceneSnap::of(scene);
        tape->cycle(std::move(ev));
    }
    return tape_path;
}

namespace rc::countable::trk::testing
{
struct SliceV0 { std::int32_t index = 3; float confidence = 0.7f; float retired = 1.0f; };
template <class V> void fields(V& v, SliceV0& x) { v("index", x.index); v("confidence", x.confidence); v("retired", x.retired); }
}

int main(int argc, char** argv)
{
    const fs::path dir = fs::temp_directory_path() / "countable_tracker_replay_test";
    fs::remove_all(dir);

    // 1. closed loop
    int births = 0;
    const std::string tape = live_run(dir, births);
    CHECK(births == 2);   // A and B; the 3-frame phantom never matures
    const auto r = trk::replay_tape(tape, dir.string());
    for (const auto& m : r.mismatches) std::printf("  %s\n", m.c_str());
    std::printf("tracker_replay_test: %d cycles, births live %d replay %d, %d tracks from the replayed engine (%d recorded), "
                "engine %d/%d results bit-identical, max fp diff %.3g cov diff %.3g; speed %.2f scene s in %.4f wall s = %.0fx real time\n",
                r.cycles, r.births_live, r.births_replay, r.replayed_tracks, r.recorded_tracks, r.engine_results - r.engine_result_mismatches,
                r.engine_results, r.max_fp_diff, r.max_cov_diff, r.scene_span_s, r.wall_s, r.wall_s > 0 ? r.scene_span_s / r.wall_s : 0.0);
    CHECK(r.error.empty());
    CHECK(r.cycles == 160);
    CHECK(r.births_live == 2 and r.births_replay == 2);
    CHECK(r.replayed_tracks > 200 and r.engine_results > 200);
    CHECK(r.reproduced());

    // 2. teeth: one slice of A moved 0.5 m in the cycle that would have been its birth's last look
    {
        const std::string bad = (dir / "tracker_nightstand_bad.bin").string();
        trk::TapeReader rd;
        CHECK(rd.open(tape));
        auto w = trk::TapeWriter::open(bad);
        trk::TapeEvent e;
        bool moved = false;
        while (rd.next(e))
        {
            if (auto* p = std::get_if<trk::ParamsEv>(&e)) { w->params(*p); continue; }
            auto& c = std::get<trk::CycleEv>(e);
            if (not moved and not c.out.births.empty())
            {
                for (auto& pt : c.in.slices[0].points) pt.x() += 0.5f;
                c.in.slices[0].centroid.x() += 0.5f;
                moved = true;
            }
            w->cycle(c);
        }
        w.reset();
        CHECK(moved);
        const auto rb = trk::replay_tape(bad, dir.string());
        CHECK(not rb.reproduced());
        CHECK(rb.birth_mismatches + rb.assign_mismatches + rb.cand_mismatches > 0);
        std::printf("tracker_replay_test: a moved slice is caught (%d birth, %d assignment mismatching cycles)\n", rb.birth_mismatches,
                    rb.assign_mismatches);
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
    }

    // 4. a tape cut from a live run
    if (argc > 1)
    {
        const auto rf = trk::replay_tape(argv[1], argc > 2 ? argv[2] : "");
        for (const auto& m : rf.mismatches) std::printf("  %s\n", m.c_str());
        std::printf("tracker_replay_test: fixture %s: %d cycles, births live %d replay %d, %s\n", argv[1], rf.cycles, rf.births_live,
                    rf.births_replay, rf.reproduced() ? "REPRODUCED" : ("NOT REPRODUCED " + rf.error).c_str());
        CHECK(rf.reproduced());
    }

    fs::remove_all(dir);
    std::printf("tracker_replay_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
