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
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "countable_tracker_replay.h"
#include "beam_fixture.h"
#include "complement_fixture.h"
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
static bool g_persistent = false;   // 5: the persistent-path closed loop (the published covariance is then the engine's mirror)
static bool g_complement = true;    // 5: on the persistent path, each frame carries the camera mask complement (as the agent stages it)
static CountableBeliefParams engine_params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = kW; p.prior_footprint_std = 0.06f; p.prior_height_m = kH; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.persistent = g_persistent;   // off: the localisation chain enters the gate only off the persistent path (review I2 needs it to count)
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
    // the SHAPE GATE on, as the agent runs it (specificworker_lifecycle.cpp): association scores each detection's points against
    // the believed solid, so the replay must rebuild every track's shape envelope from the replayed belief (final fix, item A)
    p.shape_gate = true;
    p.shape_edge_var = 0.02f * 0.02f;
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
    if (g_persistent and g_complement)
    {   // the camera free-space term (the agent stages it on every persistent camera frame): the ZED above the robot, the mask of the
        // slice's box (its centre from the points: the front face at min y), the room outline's walls; off-image ⇒ no complement
        ts::ComplementRig rig;
        rig.cam = Eigen::Vector3f(f.robot_xy.x(), f.robot_xy.y(), 1.2f);
        float y0 = s.points.front().y();
        for (const auto& q : s.points) y0 = std::min(y0, q.y());
        const auto pixels = ts::rig_box_mask(rig, Eigen::Vector2f(s.centroid.x(), y0 + 0.5f * kW), kW, kW, kH);
        const std::vector<Eigen::Vector2f> poly{{-3, -3}, {3, -3}, {3, 3}, {-3, 3}};
        std::vector<rc::ai::beam::RoomWall> walls;
        for (std::size_t i = 0; i < poly.size(); ++i) walls.push_back({poly[i].cast<double>(), poly[(i + 1) % poly.size()].cast<double>(), 0.02});
        f.complement = ts::rig_complement(rig, pixels, f.points.size(), std::move(walls), f.foreign_boxes);
    }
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

// One live belief row, as SpecificWorker::log_track_row writes it: the PUBLISHED belief after the cycle's engine step, for every
// initialised instance; capture_ms = the packet's stamp when the instance fused a slice this cycle, else 0.
struct LiveRow
{
    std::uint64_t capture_ms = 0;
    bool measured = false;
    double t_s = 0.0;   // scene seconds since the first packet, as the replay states them
    float cx = 0, cy = 0, h = 0, w = 0, d = 0, yaw = 0, var_yaw = 0;
    Eigen::Matrix<float, 6, 6> cov;
};
// Optional disturbances of the live run (1c): from cycle steer_from, the second-born instance fuses frames of object A instead of
// its own slices, so its belief walks onto A's and the tracker's merge sweep drops one of the two; at cycle remove_at, after its
// row is logged, the first-born instance is removed outside the tracker (as an existence removal would).
struct LiveOpts { int steer_from = 0; int remove_at = 0; };
using RowKey = std::pair<std::uint64_t, std::int64_t>;   // (node id, cycle)

// The live run (see 1): the agent's cycle, trk::run_cycle, with hooks doing what the agent's do minus the graph. Returns the tape.
static std::string live_run(const fs::path& dir, int& births_out, std::map<RowKey, LiveRow>* rows = nullptr, LiveOpts opts = {})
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
    Lcg steer_rng;
    std::uint64_t first_stamp = 0;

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
            for (auto& [id, inst] : insts) { t.push_back(trk::track_view(id, inst, false)); inst.assigned_mask_idxs.clear(); }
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
        if (first_stamp == 0) first_stamp = in.stamp_ms;

        trk::CycleEv rec = trk::run_cycle(st, std::move(in), P, scene, hooks, true);

        // the engine, after the tracker as in the agent's compute(): each instance fuses its assigned slices on a NEW observation
        // (the fitter's frame_id gate); the localisation chain's variance (I2) follows the robot's pose uncertainty, here a
        // made-up sawtooth so that the gate's share of it is never constant
        std::set<std::uint64_t> fused;   // the instances that fused a frame this cycle (the live log's `measured`)
        for (auto& [id, inst] : insts)
        {
            if (not rec.in.new_observation) continue;
            const auto fuse = [&](const CountableFrame& f)
            {
                if (not inst.ai2_initialized)
                {
                    inst.ai2_belief = CountableBelief(inst.model.s, engine_params());
                    inst.replay = replay::Writer::open((dir / std::format("{}_1_{:04d}.bin", inst.node_name, ++serial)).string());
                    CHECK(inst.replay != nullptr);
                    inst.replay->seed(inst.node_name, inst.model.s, engine_params());
                    inst.ai2_initialized = true;
                }
                inst.replay->update(k, false, f);
                const float fe = inst.ai2_belief.update(f);
                inst.replay->result(inst.ai2_belief, fe);
                ++inst.matched_frames;
                inst.model.s = inst.ai2_belief.state();
                fused.insert(id);
            };
            // 1c's steer: the second-born instance, once initialised, fuses a frame of a box sliding onto A every new observation
            // (whatever it was assigned), so its belief walks onto A's
            if (opts.steer_from > 0 and k >= opts.steer_from and id == 101 and inst.ai2_initialized)
            {   // a box sliding from B to A over 45 cycles: small steps, each within the belief's reach (a far box is clutter to it)
                const float u = std::min(1.0f, float(k - opts.steer_from) / 45.0f);
                inst.replay->inflate(5.0f, 0.1f);           // the box moves: let the belief forget (recorded, so the replay follows)
                inst.ai2_belief.inflate_for_age(5.0f, 0.1f);
                fuse(frame_of(slice_of_box(0, B + u * (A - B), steer_rng, 0.9f)));
                continue;
            }
            for (const int si : inst.assigned_mask_idxs) fuse(frame_of(*trk::slice_of(rec.in, si)));
            inst.chain_cov_xx = 0.004f * float(1 + k % 5);
            inst.chain_cov_yy = 0.002f * float(1 + k % 3);
        }
        // the live track log's rows (log_track_row): the published belief after this cycle's engine step
        if (rows)
            for (const auto& [id, inst] : insts)
            {
                if (not inst.ai2_initialized) continue;
                const auto& b = inst.ai2_belief;
                const auto& s = b.state();
                LiveRow r;
                r.measured = fused.contains(id);
                r.capture_ms = r.measured ? rec.in.stamp_ms : 0;
                r.cx = s.cx; r.cy = s.cy; r.h = b.params().span().height(s.H); r.w = s.w; r.d = s.h; r.yaw = s.yaw;
                r.var_yaw = b.yaw_marginal_var();
                r.t_s = scene.interval_s(first_stamp, rec.in.stamp_ms);
                r.cov = b.covariance();
                (*rows)[{id, rec.in.cycle}] = r;
            }
        if (opts.remove_at == k) insts.erase(100);   // after its row: the live log has this cycle, the tape's next snapshot has no 100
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
// A CoreParams as written before shape_envelope_bbox existed (only shape_gate of the shape fields): the key is absent on the tape.
struct CoreParamsNoEnvelope { bool shape_gate = false; };
template <class V> void fields(V& v, CoreParamsNoEnvelope& x) { v("shape_gate", x.shape_gate); }
struct ParamsEvNoEnvelope { std::string agent; std::int64_t run = 0; CoreParamsNoEnvelope params; };
template <class V> void fields(V& v, ParamsEvNoEnvelope& x) { v("agent", x.agent); v("run", x.run); v("params", x.params); }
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

// The replayed belief rows (replay_tape's on_belief) against the live run's: one per (instance, cycle) the live run logged — less
// the ones the report counts as dropped — with the same measured flag and capture stamp and, bit for bit, the same published state,
// yaw marginal variance and covariance. The instance `recorded_id` (its dump deleted) must come from the tape instead: replayed =
// false, the footprint as recorded (bit for bit), the height, yaw variance and covariance NaN.
static bool bits_eq(const void* a, const void* b, std::size_t n) { return std::memcmp(a, b, n) == 0; }
static std::vector<RowKey> check_rows(const char* what, const std::map<RowKey, LiveRow>& live, const std::vector<trk::BeliefRow>& rows,
                                     const trk::ReplayReport& rep, std::uint64_t recorded_id)
{
    std::vector<RowKey> missing_keys;
    std::map<RowKey, const trk::BeliefRow*> by;
    int dup = 0, missing = 0, extra = 0, meas = 0, flag = 0, state = 0, cov = 0, n_rec = 0, n_measured = 0;
    for (const auto& r : rows) if (not by.emplace(RowKey{r.node_id, r.cycle}, &r).second) ++dup;
    for (const auto& [key, r] : by) if (not live.contains(key)) ++extra;
    for (const auto& [key, l] : live)
    {
        const auto it = by.find(key);
        if (it == by.end()) { ++missing; missing_keys.push_back(key); continue; }
        const trk::BeliefRow& r = *it->second;
        const bool rec = r.node_id == recorded_id;
        n_rec += rec ? 1 : 0;
        n_measured += r.measured ? 1 : 0;
        if (r.measured != l.measured or r.capture_ms != l.capture_ms or not bits_eq(&r.t_s, &l.t_s, sizeof r.t_s)) ++meas;
        if (r.replayed == rec) ++flag;
        if (not (bits_eq(&r.cx, &l.cx, 4) and bits_eq(&r.cy, &l.cy, 4) and bits_eq(&r.w, &l.w, 4) and bits_eq(&r.d, &l.d, 4)
                 and bits_eq(&r.yaw, &l.yaw, 4))) ++state;
        if (rec)
        {
            if (not (std::isnan(r.h) and std::isnan(r.var_yaw_marg) and r.cov.array().isNaN().all())) ++cov;
        }
        else
        {
            if (not (bits_eq(&r.h, &l.h, 4) and bits_eq(&r.var_yaw_marg, &l.var_yaw, 4))) ++state;
            if (not bits_eq(r.cov.data(), l.cov.data(), sizeof(float) * 36)) ++cov;
        }
    }
    std::printf("tracker_replay_test: belief rows (%s): live %zu, replayed %zu (measured %d, from the tape %d), dropped last rows %d; "
                "missing %d extra %d duplicate %d; differ: measured/stamp %d, replayed flag %d, state %d, covariance %d\n", what,
                live.size(), rows.size(), n_measured, n_rec, rep.dropped_last_rows, missing, extra, dup, meas, flag, state, cov);
    CHECK(rows.size() + std::size_t(rep.dropped_last_rows) == live.size());
    CHECK(missing == rep.dropped_last_rows and extra == 0 and dup == 0);
    CHECK(meas == 0 and flag == 0 and state == 0 and cov == 0);
    CHECK(n_measured > 0);
    CHECK((recorded_id == 0) == (n_rec == 0));
    // PER INSTANCE (1c, final fix C1): a reproduced run names no instance, and every row says REPRODUCED on both verdicts
    CHECK(rep.differing_decisions.empty() and rep.differing_values.empty());
    CHECK(std::ranges::all_of(rows, [](const trk::BeliefRow& r) { return r.decisions_reproduced and r.values_reproduced; }));
    return missing_keys;
}
static trk::ReplayReport replay_rows(const std::string& tape, const std::string& dump_dir, std::vector<trk::BeliefRow>& out)
{
    out.clear();
    return trk::replay_tape(tape, dump_dir, RC_BUILD_ID, false, {}, [&](const trk::BeliefRow& r) { out.push_back(r); });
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
    std::map<RowKey, LiveRow> live_rows;
    const std::string tape = live_run(dir, births, &live_rows);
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

    // 1b. the replayed beliefs (object replay bench, Task 1): the row emitted at tape cycle k is the belief at the end of cycle
    //     k-1's engine step (the tape's snapshot precedes the cycle's update), the last cycle's from a final flush of each stream
    {
        std::vector<trk::BeliefRow> rows;
        const auto rb = replay_rows(tape, dir.string(), rows);
        CHECK(rb.reproduced() and rb.dropped_last_rows == 0 and rb.shape_centre_only == 0);
        check_rows("all dumps", live_rows, rows, rb, 0);
        // one instance's dump deleted: its rows come from the tape (counted, never dropped silently); its last row has no
        // recorded state after the last cycle, so it is counted in dropped_last_rows
        const std::uint64_t victim = live_rows.begin()->first.first;
        const fs::path dir2 = dir / "missing_dump";
        fs::create_directories(dir2);
        int deleted = 0;
        for (const auto& f : fs::directory_iterator(dir))
        {
            if (not f.is_regular_file()) continue;
            if (f.path().filename().string().starts_with(std::format("nightstand_{}_", victim))) { ++deleted; continue; }
            fs::copy_file(f.path(), dir2 / f.path().filename());
        }
        CHECK(deleted == 1);
        const auto rm = replay_rows(tape, dir2.string(), rows);
        CHECK(rm.missing_dumps == 1 and rm.truncated_dumps == 0 and rm.recorded_tracks > 0 and rm.dropped_last_rows == 1);
        // with no dump the instance has no replayed solid: its track-cycles gate on the centre alone, and are counted
        std::printf("tracker_replay_test: one dump deleted: shape gate centre-only track-cycles %d\n", rm.shape_centre_only);
        CHECK(rm.shape_centre_only > 0);
        check_rows("one dump deleted", live_rows, rows, rm, victim);
        // (final fix I2) the same dump cut short instead of deleted: counted as TRUNCATED (not missing), never silently
        const fs::path dir3 = dir / "truncated_dump";
        fs::create_directories(dir3);
        for (const auto& f : fs::directory_iterator(dir))
        {
            if (not f.is_regular_file()) continue;
            fs::copy_file(f.path(), dir3 / f.path().filename());
            if (f.path().filename().string().starts_with(std::format("nightstand_{}_", victim)))
                fs::resize_file(dir3 / f.path().filename(), fs::file_size(f.path()) - 7);
        }
        const auto rt = replay_rows(tape, dir3.string(), rows);
        std::printf("tracker_replay_test: one dump truncated: missing %d, truncated %d, from the tape %d\n", rt.missing_dumps,
                    rt.truncated_dumps, rt.recorded_tracks);
        CHECK(rt.missing_dumps == 0 and rt.truncated_dumps == 1 and rt.no_dump_instances == 0);
    }

    // 1c. instances that vanish between two snapshots. (a) A merge: the dropped instance's last row is the cycle before the merge
    //     (the merge runs in the tracker, before that cycle's engine step: the live log has no row for it), so nothing is lost and
    //     dropped_last_rows stays 0 — the merge exclusion. (b) A removal outside the tracker after the cycle's row was logged: the
    //     next snapshot has no instance, so that row is lost and counted (dropped_last_rows = 1, the one missing key).
    {
        int bm = 0;
        std::map<RowKey, LiveRow> live_m;
        const fs::path dm = dir / "merge";
        const std::string tape_m = live_run(dm, bm, &live_m, {.steer_from = 100});
        std::vector<trk::BeliefRow> rows;
        const auto rm = replay_rows(tape_m, dm.string(), rows);
        std::printf("tracker_replay_test: merge case: births %d, merges live %d replay %d, %s\n", bm, rm.merges_live, rm.merges_replay,
                    rm.verdict().c_str());
        // the merged-away instance vanished mid-run: its live rows end before the last cycle, and the replay still has every one
        std::map<std::uint64_t, std::int64_t> last_cycle;
        for (const auto& [key, l] : live_m) last_cycle[key.first] = std::max(last_cycle[key.first], key.second);
        CHECK(std::ranges::count_if(last_cycle, [](const auto& kv) { return kv.second < 160; }) == 1);
        CHECK(rm.reproduced() and rm.merges_live >= 1 and rm.dropped_last_rows == 0);
        // --merges-csv: the replay's merge pairs, one per counted merge, each keep != drop, ids non-zero
        CHECK(int(rm.merge_pairs.size()) == rm.merges_replay);
        CHECK(std::ranges::all_of(rm.merge_pairs, [](const auto& m) { return m.keep != 0 and m.drop != 0 and m.keep != m.drop; }));
        const auto miss_m = check_rows("merge", live_m, rows, rm, 0);
        CHECK(miss_m.empty());

        int br = 0;
        std::map<RowKey, LiveRow> live_r;
        const fs::path dr = dir / "removal";
        const std::string tape_r = live_run(dr, br, &live_r, {.remove_at = 120});
        const auto rr = replay_rows(tape_r, dr.string(), rows);
        std::printf("tracker_replay_test: removal case: births %d, %s\n", br, rr.verdict().c_str());
        CHECK(rr.reproduced() and rr.dropped_last_rows == 1);
        CHECK(live_r.contains({100, 120}) and not live_r.contains({100, 121}));
        const auto miss_r = check_rows("removal", live_r, rows, rr, 0);
        CHECK(miss_r.size() == 1 and miss_r.front() == RowKey(100, 120));
    }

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
        // 1c: the lines name the instances (a birth's new ids, a detection's track ids), and the instances are marked DIFFERS
        //     -- on their DECISIONS (final fix C1)
        CHECK(not rb.differing_decisions.empty());
        CHECK(std::ranges::any_of(rb.mismatches, [](const std::string& m) { return m.find("new ids [1") != std::string::npos
                                                                                    or m.find("det ") != std::string::npos; }));
        for (const auto& m : rb.mismatches) std::printf("    %s\n", m.c_str());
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
            // 1c: no cap on the lines: every mismatching cycle has its line
            CHECK(int(rc_.mismatches.size()) >= rc_.birth_mismatches + rc_.assign_mismatches + rc_.cand_mismatches);
        }
    }
    // 2c. the chain variances (review I2): a tape whose instances carry no chain variance must not reproduce the live gate
    {
        const std::string nochain = (dir / "tracker_nightstand_nochain.bin").string();
        CHECK(rewrite(tape, nochain, [](trk::CycleEv& c) { for (auto& i : c.insts) i.chain_xx = i.chain_yy = 0.0f; }));
        const auto rn = trk::replay_tape(nochain, dir.string(), RC_BUILD_ID);
        std::printf("tracker_replay_test: chain variances dropped: max cov diff %.3g -> %s\n", rn.max_cov_diff, rn.verdict().c_str());
        CHECK(rn.max_cov_diff > 0.0 and not rn.reproduced());
        CHECK(not rn.differing_values.empty());
    }
    // 2d. PER INSTANCE (1c): the tape's footprint of ONE instance (B, id 101) altered from cycle 100 — every decision and engine result
    //     still agrees, so only that instance DIFFERS, from the row of cycle 99 on (the snapshot at 100 closes cycle 99); A stays REPRODUCED
    {
        const std::string one = (dir / "tracker_nightstand_one.bin").string();
        CHECK(rewrite(tape, one, [](trk::CycleEv& c) { if (c.in.cycle >= 100) for (auto& i : c.insts) if (i.id == 101) i.fp.cx += 1e-3f; }));
        std::vector<trk::BeliefRow> rows;
        const auto ro = replay_rows(one, dir.string(), rows);
        // a footprint is a VALUE: every decision still agrees (final fix C1)
        CHECK(not ro.reproduced() and ro.differing_values == (std::set<std::uint64_t>{101}) and ro.differing_decisions.empty());
        int a_rows = 0, a_diff = 0, b_before = 0, b_before_diff = 0, b_after = 0, b_after_rep = 0, dec_diff = 0;
        for (const auto& b : rows)
        {
            if (b.node_id == 100) { ++a_rows; a_diff += not b.values_reproduced; }
            if (b.node_id == 101 and b.cycle < 99) { ++b_before; b_before_diff += not b.values_reproduced; }
            if (b.node_id == 101 and b.cycle >= 99) { ++b_after; b_after_rep += b.values_reproduced; }
            dec_diff += not b.decisions_reproduced;
        }
        std::printf("tracker_replay_test: one instance's tape footprint altered: values differ {101} = %d; rows A %d (DIFFERS %d), B before "
                    "%d (DIFFERS %d), B from cycle 99 %d (REPRODUCED %d); rows with decision DIFFERS %d\n",
                    ro.differing_values == (std::set<std::uint64_t>{101}), a_rows, a_diff, b_before, b_before_diff, b_after, b_after_rep,
                    dec_diff);
        CHECK(a_rows > 0 and a_diff == 0 and b_before > 0 and b_before_diff == 0 and b_after > 0 and b_after_rep == 0 and dec_diff == 0);
        CHECK(std::ranges::any_of(ro.mismatches, [](const std::string& m) { return m.find("instance 101") != std::string::npos; }));
    }

    // 2e. (final fix C1) an ENGINE-VALUE-only change: instance B's (101) engine seeded with a 1 % wider footprint prior --
    //     a stand-in for a code change to the update. Its engine results stop reproducing bit for bit (value DIFFERS), but the tracker
    //     takes every decision as live did (decision REPRODUCED for every instance); A (100) reproduces on both. The tape-level
    //     verdict is unchanged: something differs, so NOT REPRODUCED.
    {
        std::vector<trk::BeliefRow> rows;
        const auto re = trk::replay_tape(tape, dir.string(), RC_BUILD_ID, false, {}, [&](const trk::BeliefRow& r) { rows.push_back(r); },
                                         [](std::uint64_t id, CountableBeliefParams& p) { if (id == 101) p.prior_footprint_std *= 1.01f; });
        int dec_diff = 0, a_val_diff = 0, b_val_last = -1;
        for (const auto& b : rows)
        {
            dec_diff += not b.decisions_reproduced;
            if (b.node_id == 100) a_val_diff += not b.values_reproduced;
            if (b.node_id == 101) b_val_last = b.values_reproduced ? 1 : 0;
        }
        std::printf("tracker_replay_test: engine value changed on 101: %s; engine mismatches %d; decisions differ %zu, values differ %zu "
                    "{101} = %d; rows: decision DIFFERS %d, A value DIFFERS %d, B last row value %s\n", re.verdict().c_str(),
                    re.engine_result_mismatches, re.differing_decisions.size(), re.differing_values.size(),
                    re.differing_values == (std::set<std::uint64_t>{101}), dec_diff, a_val_diff,
                    b_val_last == 0 ? "DIFFERS" : "REPRODUCED");
        for (const auto& m : re.mismatches) std::printf("    %s\n", m.c_str());
        CHECK(re.engine_result_mismatches > 0 and re.verdict() == "NOT REPRODUCED");
        CHECK(re.differing_decisions.empty() and re.differing_values == (std::set<std::uint64_t>{101}));
        CHECK(dec_diff == 0 and a_val_diff == 0 and b_val_last == 0);
    }

    // 2f. SCRIPTED ANSWERS (ask-when-unsure plan 2, Task 5), on a persistent-path tape: a stated width is held to the end, its neighbour
    //     is untouched; an unknown node is never given; "not one of these" removes the object and the replay bears nothing on its place.
    {
        g_persistent = true;
        const fs::path pdir = dir / "answers";
        fs::create_directories(pdir);
        int n = 0;
        const std::string ptape = live_run(pdir, n, nullptr);
        g_persistent = false;
        const auto go = [&](std::vector<trk::ScriptedAnswer> a, std::vector<trk::BeliefRow>& rows, trk::AnswerScript& s)
        {
            s.answers = std::move(a); s.after_unexplained = 0;
            return trk::replay_tape(ptape, pdir.string(), RC_BUILD_ID, false, {}, [&](const trk::BeliefRow& r) { rows.push_back(r); }, {}, {}, {}, {}, {}, &s);
        };
        const auto claim = [](std::uint64_t id, const char* c) { return trk::ScriptedAnswer{id, *rc::reported::decode_claim(c)}; };
        std::vector<trk::BeliefRow> base, rows;
        trk::AnswerScript s0, s1, s2;
        go({claim(99, "exists|x")}, base, s0);
        CHECK(not s0.answers[0].given);
        const auto r1 = go({claim(100, "size|nightstand_100#w#0.6#0.05")}, rows, s1);
        CHECK(s1.answers[0].given and not s1.answers[0].refused);
        int held = 0, off = 0, b_diff = 0;
        CHECK(rows.size() == base.size());
        for (std::size_t k = 0; k < rows.size() and k < base.size(); ++k)
        {
            if (rows[k].node_id == 100 and k > 0) (std::abs(rows[k].w - 0.6f) < 0.01f ? held : off) += 1;
            if (rows[k].node_id != 100) b_diff += rows[k].w != base[k].w;
        }
        rows.clear();
        const auto r2 = go({claim(100, "is_not|nightstand_100#nightstand")}, rows, s2);
        int near_a = 0;
        for (const auto& b : r2.births) if (b.starts_with("replay") and b.contains("born") and b.contains("id=100") == false and b.contains("id=101") == false) ++near_a;
        std::printf("tracker_replay_test: scripted width: rows held %d, not %d (the first), neighbour's changed %d; denied: %zu gone, further births %d\n",
                    held, off, b_diff, s2.gone.size(), near_a);
        CHECK(held > 10 and off <= 1 and b_diff == 0);
        CHECK(s2.gone.contains(100) and not s2.gone.contains(101) and s2.denials.size() == 1 and near_a == 0);
        static_cast<void>(r1);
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

    // 3b. shape_envelope_bbox (spec 2026-12-25 §5): tape-recorded; a tape written without the key reads back off
    {
        const std::string tp = (dir / "tracker_envelope_params.bin").string();
        {
            auto w = trk::TapeWriter::open(tp);
            CHECK(w != nullptr);
            trk::CoreParams on = core_params();
            on.shape_envelope_bbox = true;
            on.one_question = true;   // spec 2026-12-26 one-question §4.1
            w->params({"envelope_test", 1, on, RC_BUILD_ID});
        }
        trk::TapeReader rd;
        trk::TapeEvent e;
        CHECK(rd.open(tp) and rd.next(e) and std::holds_alternative<trk::ParamsEv>(e));
        CHECK(std::get<trk::ParamsEv>(e).params.shape_envelope_bbox);
        CHECK(std::get<trk::ParamsEv>(e).params.one_question);
        CHECK(std::get<trk::ParamsEv>(e).params.shape_gate);   // its neighbours are untouched
        const std::string old = (dir / "tracker_envelope_old.bin").string();
        {
            std::ofstream f(old, std::ios::binary | std::ios::trunc);
            const std::uint32_t ver = trk::kTapeVersion, type = 1;
            f.write(trk::kTapeMagic, sizeof trk::kTapeMagic);
            f.write(reinterpret_cast<const char*>(&ver), sizeof ver);
            const std::string payload = replay::encode(trk::testing::ParamsEvNoEnvelope{"old", 1, {true}});
            const std::uint64_t len = payload.size();
            f.write(reinterpret_cast<const char*>(&type), sizeof type);
            f.write(reinterpret_cast<const char*>(&len), sizeof len);
            f.write(payload.data(), std::streamsize(len));
        }
        trk::TapeReader rd2;
        trk::TapeEvent e2;
        CHECK(rd2.open(old) and rd2.next(e2) and std::holds_alternative<trk::ParamsEv>(e2));
        CHECK(std::get<trk::ParamsEv>(e2).params.shape_gate and not std::get<trk::ParamsEv>(e2).params.shape_envelope_bbox);
        CHECK(not std::get<trk::ParamsEv>(e2).params.one_question);   // a tape written before the field replays with it off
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

    // 5. the persistent path (the agents' live setting, Model.LidarMeasuresOnGated): the rows carry the published state and the
    //    float covariance the engine mirrors, bit for bit — the check is not run on a flag-off covariance only
    {
        g_persistent = true;
        const fs::path dirp = dir / "persistent";
        int births_p = 0;
        std::map<RowKey, LiveRow> live_p;
        const std::string tape_p = live_run(dirp, births_p, &live_p);
        std::vector<trk::BeliefRow> rows;
        const auto rp = replay_rows(tape_p, dirp.string(), rows);
        std::printf("tracker_replay_test: persistent: births %d, %d cycles, engine %d/%d results bit-identical: %s\n", births_p, rp.cycles,
                    rp.engine_results - rp.engine_result_mismatches, rp.engine_results, rp.verdict().c_str());
        CHECK(births_p >= 1 and rp.reproduced() and rp.engine_results > 0);
        std::printf("tracker_replay_test: persistent: complement on %d updates, %d rebuilt, %d failed the probe guard\n", rp.complements,
                    rp.complements_rebuilt, rp.complement_probe_frames);
        CHECK(rp.complements > 0 and rp.complements_rebuilt == rp.complements and rp.complement_probe_frames == 0);
        CHECK(rp.complements_unrecorded == 0);   // (final fix I3) every complement carries its recorded inputs
        check_rows("persistent", live_p, rows, rp, 0);
        float max_cov = 0.0f;
        for (const auto& b : rows) max_cov = std::max(max_cov, b.cov.cwiseAbs().maxCoeff());
        CHECK(max_cov > 0.0f);
        // the complement is not inert: the same closed loop without it publishes other beliefs (so the bit-identity above cannot
        // hold with the term off on both sides)
        g_complement = false;
        std::map<RowKey, LiveRow> live_off;
        int births_off = 0;
        (void)live_run(dir / "persistent_nocomp", births_off, &live_off);
        g_complement = true;
        int differ = 0, common = 0;
        for (const auto& [key, r] : live_p)
            if (auto it = live_off.find(key); it != live_off.end())
            {
                ++common;
                differ += std::memcmp(&r.cx, &it->second.cx, sizeof r.cx) != 0 or std::memcmp(&r.w, &it->second.w, sizeof r.w) != 0
                          or std::memcmp(&r.h, &it->second.h, sizeof r.h) != 0 or std::memcmp(&r.d, &it->second.d, sizeof r.d) != 0;
            }
        std::printf("tracker_replay_test: persistent: the complement changed %d of %d common belief rows\n", differ, common);
        CHECK(common > 0 and differ > 0);
        g_persistent = false;
    }

    if (not keep) fs::remove_all(dir);
    else std::printf("tracker_replay_test: kept %s\n", dir.c_str());
    std::printf("tracker_replay_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
