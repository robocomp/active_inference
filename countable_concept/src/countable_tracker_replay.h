// countable_tracker_replay.h — re-run a recorded tracker tape (countable_tracker_tape.h) through the AGENT's own cycle
// (run_cycle, countable_tracker_cycle.h: the same orchestration, merge sweep, detections, InstanceTracker, bursts and birth
// decisions the agent runs) and the SAME engine (each instance's Model.ReplayDump stream stepped to the point the live tracker saw
// it), on the scene clock, and compare every decision with the live one (TR1).
//
// Per cycle:
//   1. each live instance's engine stream is stepped to its recorded event count (rc::replay::Stepper); its footprint and gate
//      covariance come from the REPLAYED belief, with the recorded localisation-chain variances (review I2); an instance with no
//      dump or not yet initialised keeps the recorded footprint and covariance (counted as `recorded_tracks`);
//   2. run_cycle with the replay's hooks: the merge sweep runs on those instances, the recall candidates are the ones the live
//      cycle was offered, a born candidate takes the node id the live run created;
//   3. merges, track order, assignment, candidate ids, the WAIT hold and births (det, position, fate, resurrection) are compared
//      with the live cycle's; the replayed footprints/covariances with the recorded ones; each live engine result bit for bit.
// The instance SET is the tape's: removals made outside the tracker (existence, class factor, a room change) are read from the
// next cycle's instance list, not re-decided — exact for reproduction, the honest limit for a counterfactual.
// BELIEFS (object replay bench, Task 1): replay_tape's on_belief receives the replayed PUBLISHED belief of every initialised
// instance per cycle, as SpecificWorker::log_track_row writes it to the live track log (state, height = span().height(H), the
// float covariance(), yaw_marginal_var()). TIMING: the tape's instance snapshot is taken in the tracker, BEFORE the cycle's engine
// step, so the stream stepped at tape cycle k holds the belief at the END of cycle k-1 — the live row of cycle k-1. The row emitted
// at cycle k therefore describes cycle k-1 (its cycle, capture stamp and scene time); measured = the stream absorbed an update
// since the instance's previous row (capture_ms = cycle k-1's stamp, else 0, as the live log). The last cycle's rows come from a
// final flush of each replayed stream to its end. An instance with no usable dump gives a row from the tape's footprint
// (replayed = false; height, yaw variance and covariance NaN; measured from its matched_frames). An instance that vanishes between
// two snapshots other than by a tracker merge (existence, class factor, a room change) loses its last row, as does a tape-only
// instance at the end; dropped_last_rows counts them (an upper bound: a removal before the engine step logged no live row either).
// SUPERSET: the replay emits a row for EVERY initialised instance on EVERY cycle, but the live agent skips its row on an unmeasured
// cycle while the instance is barely born (matched_looks < MatchedFramesBeforeAging: SpecificWorker::process_countable_node returns
// before log_track_row). The tape does not carry matched_looks, so those unmeasured rows are in the replay and not in the live log
// (their values repeat the previous row: such a belief is not aged either). The MEASURED rows are one-to-one with the live log's.
// A consumer that compares with the live log, or averages over updates as the live log would, must filter measured == 1.
// BUILD (review I3): the tape names the build that recorded it (ParamsEv.build_id); a replay by another build — or of a v1 tape,
// which names none — is a COUNTERFACTUAL even when every decision agrees; REPRODUCED needs the same build and no difference.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "countable_tracker_cycle.h"

namespace rc::countable::trk
{

struct ReplayReport
{
    int cycles = 0, cycles_with_dets = 0;
    int births_live = 0, births_replay = 0, birth_mismatches = 0;
    int merges_live = 0, merges_replay = 0, merge_mismatches = 0;
    int assign_mismatches = 0, cand_mismatches = 0, track_order_mismatches = 0, hold_mismatches = 0;
    int replayed_tracks = 0, recorded_tracks = 0, missing_dumps = 0;
    // on_belief's rows; the instances' last rows the tape cannot give (see BELIEFS). belief_rows is a SUPERSET of the live track
    // log's rows (the unmeasured rows of barely-born instances, which the live log skips): compare or average on measured == 1 only.
    int belief_rows = 0, dropped_last_rows = 0;
    double max_fp_diff = 0.0, max_cov_diff = 0.0;     // replayed vs recorded instance footprint / gate covariance
    int engine_results = 0, engine_result_mismatches = 0;   // the live ResultEv vs the replayed belief (bit for bit)
    double scene_span_s = 0.0, wall_s = 0.0;
    std::uint32_t tape_version = 0;
    std::string tape_build, replay_build;
    std::vector<std::string> births, mismatches;      // one line each (births: live and replay, on the scene clock)
    std::string error;
    bool same_build() const { return not tape_build.empty() and tape_build != "unknown" and tape_build == replay_build; }
    bool decisions_equal() const
    {
        return error.empty() and birth_mismatches == 0 and merge_mismatches == 0 and assign_mismatches == 0 and cand_mismatches == 0
               and track_order_mismatches == 0 and hold_mismatches == 0 and engine_result_mismatches == 0 and max_fp_diff == 0.0
               and max_cov_diff == 0.0;
    }
    bool reproduced() const { return decisions_equal() and same_build(); }
    // REPRODUCED (same build, nothing differs) · NOT REPRODUCED (same build, something differs: the record or the replay is wrong) ·
    // COUNTERFACTUAL, AGREES / COUNTERFACTUAL, DIFFERS (another build, or a tape that names none)
    std::string verdict() const
    {
        if (same_build()) return decisions_equal() ? "REPRODUCED" : "NOT REPRODUCED";
        return decisions_equal() ? "COUNTERFACTUAL, AGREES" : "COUNTERFACTUAL, DIFFERS";
    }
};

// One replayed belief row (BELIEFS above): the published belief at the end of tape cycle `cycle`'s engine step, in the track
// log's names: h = the vertical extent (span().height(H)), d = the state's h (depth); cov over θ = (cx, cy, H, w, h, yaw) =
// (cx, cy, h, w, d, yaw) in track-log names, the float covariance() every reader sees.
struct BeliefRow
{
    std::uint64_t node_id = 0;
    std::string node;
    std::int64_t cycle = 0;           // the tape cycle described (the live run's tracker cycle)
    std::uint64_t capture_ms = 0;     // the cycle's packet stamp when measured, else 0 (as the live log)
    double t_s = 0.0;                 // scene seconds since the tape's first packet, at that cycle
    bool measured = false, replayed = false;
    float cx = 0, cy = 0, h = 0, w = 0, d = 0, yaw = 0;
    float var_yaw_marg = 0;           // yaw_marginal_var(): the live log's sd_yaw is its sqrt
    Eigen::Matrix<float, 6, 6> cov = Eigen::Matrix<float, 6, 6>::Zero();
};

namespace detail
{
inline BeliefRow belief_row(const CountableBelief& b)
{
    BeliefRow r;
    const auto& s = b.state();
    r.cx = s.cx; r.cy = s.cy; r.h = b.params().span().height(s.H); r.w = s.w; r.d = s.h; r.yaw = s.yaw;
    r.var_yaw_marg = b.yaw_marginal_var();
    r.cov = b.covariance();
    r.replayed = true;
    return r;
}
inline BeliefRow recorded_row(const rc::geom::Footprint& fp)
{
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    BeliefRow r;
    r.cx = fp.cx; r.cy = fp.cy; r.h = nan; r.w = fp.w; r.d = fp.h; r.yaw = fp.yaw;
    r.var_yaw_marg = nan;
    r.cov.setConstant(nan);
    return r;
}

// The replay's view of an instance: the fields the agent's templates (track_view, merge_sweep) read.
struct BeliefView
{
    const CountableBelief* b = nullptr;              // the replayed belief; null ⇒ the recorded covariance
    Eigen::Matrix<float, 6, 6> rec = Eigen::Matrix<float, 6, 6>::Zero();
    Eigen::Matrix<float, 6, 6> covariance() const { return b ? b->covariance() : rec; }
    Eigen::Vector2f published_chain_var(float x, float y) const { return b ? b->published_chain_var(x, y) : Eigen::Vector2f::Zero(); }
};
struct ModelView
{
    struct S { float cx = 0, cy = 0, w = 0, h = 0, yaw = 0; } s;
    const S& state() const { return s; }
};
struct RInst
{
    ModelView model;
    BeliefView ai2_belief;
    bool ai2_initialized = false;
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;
    int matched_frames = 0;
};
// The live map's iteration order, with the find/erase the shared sweep uses.
struct Ordered
{
    std::vector<std::pair<std::uint64_t, RInst>> v;
    std::size_t size() const { return v.size(); }
    auto begin() { return v.begin(); }
    auto end() { return v.end(); }
    auto find(std::uint64_t id) { return std::ranges::find_if(v, [&](const auto& p) { return p.first == id; }); }
    void erase(std::uint64_t id) { if (auto it = find(id); it != v.end()) v.erase(it); }
};
inline double fp_diff(const rc::geom::Footprint& a, const ModelView::S& b)
{
    return std::max({std::abs(double(a.cx) - b.cx), std::abs(double(a.cy) - b.cy), std::abs(double(a.w) - b.w),
                     std::abs(double(a.h) - b.h), std::abs(double(a.yaw) - b.yaw)});
}
}   // namespace detail

// tape: the tracker tape; dump_dir: where the instances' dumps are (looked up by file name; default the tape's directory);
// replay_build: this binary's build id (RC_BUILD_ID); tweak: a test hook that alters the core's params before the replay (a stand-in
// for a code change to a gate — the teeth check); on_belief: the replayed beliefs (BELIEFS above), one call per row.
inline ReplayReport replay_tape(const std::string& tape, std::string dump_dir, const std::string& replay_build, bool verbose = false,
                                const std::function<void(CoreParams&)>& tweak = {},
                                const std::function<void(const BeliefRow&)>& on_belief = {})
{
    namespace fs = std::filesystem;
    ReplayReport rep;
    rep.replay_build = replay_build;
    const auto t0 = std::chrono::steady_clock::now();
    if (dump_dir.empty()) dump_dir = fs::path(tape).parent_path().string();
    TapeReader rd;
    if (not rd.open(tape)) { rep.error = rd.error(); return rep; }
    rep.tape_version = rd.version();
    TapeEvent e;
    if (not rd.next(e) or not std::holds_alternative<ParamsEv>(e)) { rep.error = "the tape does not start with its params"; return rep; }
    CoreParams params = std::get<ParamsEv>(e).params;
    rep.tape_build = std::get<ParamsEv>(e).build_id.empty() ? "unknown" : std::get<ParamsEv>(e).build_id;
    if (tweak) tweak(params);
    if (params.pmb) { rep.error = "Tracker.BirthModel=pmb: the PMB birth arm is not replayed (its undetected intensity needs the camera "
                                  "view and the occluders, not recorded); base only"; return rep; }

    CycleState st;
    std::map<std::string, std::unique_ptr<rc::replay::Stepper>> streams;   // by dump file name
    std::uint64_t wall_first = 0;
    const auto miss = [&](std::string s) { if (rep.mismatches.size() < 200) rep.mismatches.push_back(std::move(s)); };

    // BELIEFS: the previous tape cycle (the one this cycle's snapshot closes), each stream's update count at its last row, each
    // instance's matched_frames at its last row (the tape-only rows' measured flag), and the previous snapshot's instances
    struct PrevCycle { bool valid = false; std::int64_t cycle = 0; std::uint64_t stamp_ms = 0; double t_s = 0.0; };
    struct SnapInst { std::uint64_t id = 0; bool initialized = false; bool replayed = false; std::string node, stream; };
    PrevCycle prev;
    std::map<std::string, int> updates_at_row;
    std::map<std::uint64_t, std::int32_t> matched_at_row;
    std::vector<SnapInst> prev_snap;
    std::vector<std::uint64_t> prev_merge_drop;
    const auto emit = [&](BeliefRow row, std::uint64_t id, const std::string& node, bool measured)
    {
        row.node_id = id; row.node = node; row.cycle = prev.cycle; row.t_s = prev.t_s;
        row.measured = measured; row.capture_ms = measured ? prev.stamp_ms : 0;
        ++rep.belief_rows;
        if (on_belief) on_belief(row);
    };
    // the stream's updates since its last row (and remember the count)
    const auto absorbed = [&](const std::string& stream, const rc::replay::Stepper& sp)
    {
        int& at = updates_at_row[stream];
        const bool m = sp.updates() > at;
        at = sp.updates();
        return m;
    };

    while (rd.next(e))
    {
        auto* evp = std::get_if<CycleEv>(&e);
        if (not evp) continue;
        CycleEv& rec = *evp;
        ++rep.cycles;
        const rc::capture::SceneTime scene = rec.scene.scene();
        if (wall_first == 0 and rec.in.pkt_valid) wall_first = rec.in.stamp_ms;
        const double t_s = scene.interval_s(wall_first, rec.in.stamp_ms);

        // BELIEFS: an instance initialised in the previous snapshot, gone from this one and not merged away by the previous cycle's
        // tracker, lost its last row
        if (prev.valid)
            for (const auto& p : prev_snap)
                if (p.initialized and not std::ranges::contains(prev_merge_drop, p.id)
                    and std::ranges::none_of(rec.insts, [&](const InstIn& i) { return i.id == p.id; }))
                    ++rep.dropped_last_rows;
        std::vector<SnapInst> snap;

        // 1. the instances, from the replayed engine where the dump holds them
        detail::Ordered insts;
        for (const auto& ri : rec.insts)
        {
            detail::RInst r;
            r.model.s = {ri.fp.cx, ri.fp.cy, ri.fp.w, ri.fp.h, ri.fp.yaw};
            r.ai2_initialized = ri.initialized;
            r.chain_cov_xx = ri.chain_xx; r.chain_cov_yy = ri.chain_yy;
            r.matched_frames = ri.matched_frames;
            r.ai2_belief.rec(0, 0) = ri.cov(0, 0);
            r.ai2_belief.rec(1, 1) = ri.cov(1, 1);
            bool replayed = false;
            if (ri.initialized and not ri.dump.empty())
            {
                const std::string name = fs::path(ri.dump).filename().string();
                auto& sp = streams[name];
                if (not sp)
                {
                    sp = std::make_unique<rc::replay::Stepper>();
                    if (not sp->open((fs::path(dump_dir) / name).string())) { ++rep.missing_dumps; miss("missing dump " + name); }
                }
                if (sp->reader().error().empty() and sp->advance_to(ri.dump_events) and sp->seeded())
                {
                    const auto& s = sp->belief().state();
                    r.model.s = {s.cx, s.cy, s.w, s.h, s.yaw};
                    r.ai2_belief.b = &sp->belief();
                    replayed = true;
                }
            }
            // BELIEFS: this snapshot closes the previous cycle's engine step (a snapshot with no previous cycle has no row)
            SnapInst si{ri.id, ri.initialized, replayed, ri.node, ri.dump.empty() ? std::string{} : fs::path(ri.dump).filename().string()};
            if (prev.valid and ri.initialized)
            {
                std::int32_t& mf = matched_at_row[ri.id];
                const bool mf_grew = ri.matched_frames > mf;
                mf = ri.matched_frames;
                if (replayed)
                {
                    const auto& sp = *streams.at(si.stream);
                    emit(detail::belief_row(sp.belief()), ri.id, ri.node, absorbed(si.stream, sp));
                }
                else emit(detail::recorded_row(ri.fp), ri.id, ri.node, mf_grew);
            }
            snap.push_back(std::move(si));
            if (replayed)
            {
                ++rep.replayed_tracks;
                rep.max_fp_diff = std::max(rep.max_fp_diff, detail::fp_diff(ri.fp, r.model.s));
                const Eigen::Matrix2f c = track_cov(r.ai2_belief, r.chain_cov_xx, r.chain_cov_yy);
                rep.max_cov_diff = std::max(rep.max_cov_diff, double((c - ri.cov).cwiseAbs().maxCoeff()));
            }
            else ++rep.recorded_tracks;
            insts.v.emplace_back(ri.id, r);
        }

        // 2. the agent's cycle, with the replay's hooks
        struct Hooks
        {
            detail::Ordered& insts;
            const CycleEv& rec;
            const CoreParams& p;
            std::vector<InstIn> snapshot() { return rec.insts; }
            std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>& last, float area)
            { return merge_sweep(insts, last, area, p, [&](std::uint64_t, std::uint64_t drop, float) { insts.erase(drop); }); }
            std::vector<rc::TrackView> tracks()
            {
                std::vector<rc::TrackView> t;
                for (const auto& [id, r] : insts.v) t.push_back(track_view(id, r));
                return t;
            }
            void on_hold(bool) {}
            void on_tracked(const CycleIn&, const std::vector<rc::DetectionView>&, const rc::TrackerResult&,
                            const std::vector<rc::TrackView>&) {}
            std::vector<BirthReq> pmb_births(const CycleIn&, const std::vector<rc::DetectionView>&, const rc::TrackerResult&,
                                             const std::vector<rc::TrackView>&) { return {}; }
            std::vector<rc::RecallCand> recall()
            {
                std::vector<rc::RecallCand> r;
                for (const auto& c : rec.out.recall) r.push_back(c.cand());
                return r;
            }
            std::uint64_t birth(const BirthDecision&, std::size_t k, const std::vector<rc::DetectionView>&)
            { return k < rec.out.births.size() ? rec.out.births[k].new_id : 0; }
        } hooks{insts, rec, params};
        const CycleEv got = run_cycle(st, rec.in, params, scene, hooks, not verbose);
        if (not st.last_dets_xy.empty()) ++rep.cycles_with_dets;

        // 3. compare
        rep.merges_live += int(rec.out.merge_drop.size());
        rep.merges_replay += int(got.out.merge_drop.size());
        if (got.out.merge_keep != rec.out.merge_keep or got.out.merge_drop != rec.out.merge_drop)
        { ++rep.merge_mismatches; miss(std::format("cycle {} t={:.2f}s: merges differ (live {} / replay {})", rec.in.cycle, t_s,
                                                   rec.out.merge_drop.size(), got.out.merge_drop.size())); }
        if (got.out.track_ids != rec.out.track_ids) { ++rep.track_order_mismatches; miss(std::format("cycle {}: track set/order differs", rec.in.cycle)); }
        if (got.out.assignment != rec.out.assignment) { ++rep.assign_mismatches; miss(std::format("cycle {} t={:.2f}s: assignment differs", rec.in.cycle, t_s)); }
        if (got.out.cand_of_det != rec.out.cand_of_det) { ++rep.cand_mismatches; miss(std::format("cycle {}: candidate ids differ", rec.in.cycle)); }
        if (got.out.hold != rec.out.hold) { ++rep.hold_mismatches; miss(std::format("cycle {}: hold differs", rec.in.cycle)); }

        static constexpr const char* kFate[] = {"born", "suppressed", "deferred", "refused"};
        const auto line = [&](const char* who, const BirthRec& b)
        {
            return std::format("{:<6} cycle {:>6} t={:8.2f}s  ({:+.3f},{:+.3f})  {}{}{}", who, rec.in.cycle, t_s, b.c.x(), b.c.y(),
                               kFate[std::clamp(b.fate, 0, 3)], b.new_id ? std::format(" id={}", b.new_id) : "",
                               b.resurrected ? std::format(" resurrect uid={}", b.resurrect_uid) : "");
        };
        for (const auto& b : rec.out.births) { if (b.fate == 0) ++rep.births_live; rep.births.push_back(line("live", b)); }
        bool same = got.out.births.size() == rec.out.births.size();
        for (std::size_t k = 0; k < got.out.births.size(); ++k)
        {
            const BirthRec& b = got.out.births[k];
            if (b.fate == 0) ++rep.births_replay;
            if (k < rec.out.births.size())
            {
                const auto& l = rec.out.births[k];
                same = same and b.det == l.det and std::memcmp(b.c.data(), l.c.data(), sizeof(float) * 3) == 0 and b.fate == l.fate
                       and b.resurrected == l.resurrected and b.resurrect_uid == l.resurrect_uid and b.cand_id == l.cand_id;
            }
            rep.births.push_back(line("replay", b));
        }
        if (not same) { ++rep.birth_mismatches; miss(std::format("cycle {} t={:.2f}s: births differ", rec.in.cycle, t_s)); }
        if (wall_first != 0 and rec.in.pkt_valid) rep.scene_span_s = std::max(rep.scene_span_s, t_s);
        prev = {true, rec.in.cycle, rec.in.stamp_ms, t_s};
        prev_snap = std::move(snap);
        prev_merge_drop = rec.out.merge_drop;
    }
    if (not rd.error().empty()) rep.error = "tape: " + rd.error();
    // BELIEFS: the last cycle's rows — each replayed stream of the last snapshot stepped to its end (the events after the snapshot are
    // the last cycle's engine step); a tape-only instance has no state after the snapshot
    if (prev.valid)
        for (const auto& p : prev_snap)
        {
            if (not p.initialized or std::ranges::contains(prev_merge_drop, p.id)) continue;
            if (not p.replayed) { ++rep.dropped_last_rows; continue; }
            auto& sp = *streams.at(p.stream);
            sp.advance_to(std::numeric_limits<std::uint64_t>::max());   // false at the stream's end: expected
            emit(detail::belief_row(sp.belief()), p.id, p.node, absorbed(p.stream, sp));
        }
    for (const auto& [name, sp] : streams)
    {
        rep.engine_results += sp->results();
        rep.engine_result_mismatches += sp->result_mismatches();
    }
    rep.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

}   // namespace rc::countable::trk
