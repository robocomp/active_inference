// countable_tracker_replay.h — re-run a recorded tracker tape (countable_tracker_tape.h) through the SAME lifecycle decisions
// (countable_tracker_core.h + rc::InstanceTracker + the shared merge sweep) and the SAME engine (each instance's Model.ReplayDump
// stream stepped to the point the live tracker saw it), on the scene clock, and compare every decision with the live one (TR1).
//
// Per cycle:
//   1. each live instance's engine stream is stepped to its recorded event count (rc::replay::Stepper); the instance's footprint
//      and gate covariance are taken from the REPLAYED belief (an instance with no dump, or not yet initialised, keeps the
//      recorded ones — counted as `recorded_tracks`);
//   2. the merge sweep (rc::track::merge_overlapping_sweep, the agent's decide and keep key) runs on them;
//   3. the detections are rebuilt from the recorded slices (build_detections), the tracker associates and promotes, the bursts
//      are banked, and the births are decided (decide_births, with the recall candidates the live cycle was offered);
//   4. merges, track order, assignment, candidate ids and births (det, position, fate, resurrection) are compared with the
//      live cycle's; the replayed footprints/covariances are compared with the recorded ones.
// The instance SET is the tape's: births take the node ids the live run created, and removals made outside the tracker (the
// existence and class factors, a room change) are read from the next cycle's instance list, not re-decided. That is exact for
// reproduction; for a counterfactual engine it is the honest limit of this replay (stated in the report).
#pragma once

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "countable_tracker_tape.h"
#include "../../common/track/merge_sweep.h"

namespace rc::countable::trk
{

struct ReplayReport
{
    int cycles = 0, cycles_with_dets = 0;
    int births_live = 0, births_replay = 0, birth_mismatches = 0;
    int merges_live = 0, merges_replay = 0, merge_mismatches = 0;
    int assign_mismatches = 0, cand_mismatches = 0, track_order_mismatches = 0;
    int replayed_tracks = 0, recorded_tracks = 0, missing_dumps = 0;
    double max_fp_diff = 0.0, max_cov_diff = 0.0;     // replayed vs recorded instance footprint / gate covariance
    int engine_results = 0, engine_result_mismatches = 0;   // the live ResultEv vs the replayed belief (bit for bit)
    double scene_span_s = 0.0, wall_s = 0.0;
    std::vector<std::string> births, mismatches;      // one line each (births: live and replay, on the scene clock)
    std::string error;
    bool reproduced() const
    {
        return error.empty() and birth_mismatches == 0 and merge_mismatches == 0 and assign_mismatches == 0 and cand_mismatches == 0
               and track_order_mismatches == 0 and engine_result_mismatches == 0 and max_fp_diff == 0.0 and max_cov_diff == 0.0;
    }
};

namespace detail
{
struct RInst
{
    std::uint64_t id = 0;
    rc::geom::Footprint fp;
    Eigen::Matrix2f cov = Eigen::Matrix2f::Zero();
    bool has_cov = false;
    std::int32_t matched = 0;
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
inline double fp_diff(const rc::geom::Footprint& a, const rc::geom::Footprint& b)
{
    return std::max({std::abs(double(a.cx) - b.cx), std::abs(double(a.cy) - b.cy), std::abs(double(a.w) - b.w),
                     std::abs(double(a.h) - b.h), std::abs(double(a.yaw) - b.yaw)});
}
}   // namespace detail

// tape: the tracker tape; dump_dir: where the instances' dumps are (looked up by file name; default the tape's directory).
inline ReplayReport replay_tape(const std::string& tape, std::string dump_dir = {}, bool verbose = false)
{
    namespace fs = std::filesystem;
    ReplayReport rep;
    const auto t0 = std::chrono::steady_clock::now();
    if (dump_dir.empty()) dump_dir = fs::path(tape).parent_path().string();
    TapeReader rd;
    if (not rd.open(tape)) { rep.error = rd.error(); return rep; }
    TapeEvent e;
    if (not rd.next(e) or not std::holds_alternative<ParamsEv>(e)) { rep.error = "the tape does not start with its params"; return rep; }
    const CoreParams params = std::get<ParamsEv>(e).params;
    if (params.pmb) { rep.error = "Tracker.BirthModel=pmb: the PMB birth arm is not replayed (its undetected intensity needs the camera "
                                  "view and the occluders, not recorded); base only"; return rep; }

    rc::InstanceTracker tracker;
    rc::BirthFragment frag;
    std::vector<Eigen::Vector2f> last_dets_xy;
    std::map<std::string, std::unique_ptr<rc::replay::Stepper>> streams;   // by dump file name
    std::uint64_t wall_first = 0;
    rc::capture::SceneTime scene;
    const auto miss = [&](std::string s) { if (rep.mismatches.size() < 200) rep.mismatches.push_back(std::move(s)); };

    while (rd.next(e))
    {
        auto* evp = std::get_if<CycleEv>(&e);
        if (not evp) continue;
        CycleEv& ev = *evp;
        ++rep.cycles;
        scene = ev.scene.scene();
        if (wall_first == 0 and ev.in.pkt_valid) wall_first = ev.in.stamp_ms;
        const double t_s = scene.interval_s(wall_first, ev.in.stamp_ms);

        // 1. the instances, from the replayed engine where the dump holds them
        detail::Ordered insts;
        for (const auto& ri : ev.insts)
        {
            detail::RInst r{ri.id, ri.fp, ri.cov, ri.initialized, ri.matched_frames};
            bool replayed = false;
            if (ri.initialized and not ri.dump.empty())
            {
                const std::string name = fs::path(ri.dump).filename().string();
                auto& st = streams[name];
                if (not st)
                {
                    st = std::make_unique<rc::replay::Stepper>();
                    if (not st->open((fs::path(dump_dir) / name).string())) { ++rep.missing_dumps; miss("missing dump " + name); }
                }
                if (st->reader().error().empty() and st->advance_to(ri.dump_events) and st->seeded())
                {
                    const auto& s = st->belief().state();
                    r.fp = {s.cx, s.cy, s.w, s.h, s.yaw};
                    r.cov = track_cov(st->belief(), 0.0f, 0.0f);
                    replayed = true;
                }
            }
            if (replayed)
            {
                ++rep.replayed_tracks;
                rep.max_fp_diff = std::max(rep.max_fp_diff, detail::fp_diff(r.fp, ri.fp));
                rep.max_cov_diff = std::max(rep.max_cov_diff, double((r.cov - ri.cov).cwiseAbs().maxCoeff()));
            }
            else ++rep.recorded_tracks;
            insts.v.emplace_back(ri.id, r);
        }

        // 2. the merge sweep
        std::vector<std::uint64_t> keep, drop;
        if (params.merge_overlap > 0.0f)
            rc::track::merge_overlapping_sweep(insts,
                [&](const detail::RInst& a, const detail::RInst& b) { return merge_decide(a.fp, b.fp, params.merge_overlap); },
                [&](const detail::RInst& in)
                { return rc::merge_keep_key({in.fp.cx, in.fp.cy}, in.cov, last_dets_xy, params.detection_noise_m, in.matched); },
                [&](std::uint64_t k, std::uint64_t d, auto&, const auto&, float) { keep.push_back(k); drop.push_back(d); insts.erase(d); });
        rep.merges_live += int(ev.out.merge_drop.size());
        rep.merges_replay += int(drop.size());
        if (keep != ev.out.merge_keep or drop != ev.out.merge_drop)
        { ++rep.merge_mismatches; miss(std::format("cycle {} t={:.2f}s: merges differ (live {} / replay {})", ev.in.cycle, t_s,
                                                   ev.out.merge_drop.size(), drop.size())); }

        // 3. tracks, detections, association, births
        std::vector<rc::TrackView> tracks;
        for (const auto& [id, r] : insts.v)
        {
            rc::TrackView t;
            t.id = id;
            t.xy = {r.fp.cx, r.fp.cy};
            if (r.has_cov) { t.cov = r.cov; t.has_cov = true; }
            tracks.push_back(t);
        }
        std::vector<std::uint64_t> ids;
        for (const auto& t : tracks) ids.push_back(t.id);
        if (ids != ev.out.track_ids) { ++rep.track_order_mismatches; miss(std::format("cycle {}: track set/order differs", ev.in.cycle)); }

        tracker.set_params(tracker_params(params, &scene));
        const auto dets = build_detections(ev.in, params, not verbose);
        if (not dets.empty()) ++rep.cycles_with_dets;
        last_dets_xy.clear();
        for (const auto& d : dets) last_dets_xy.push_back(d.xy);
        const bool hold = not ev.in.has_polygon;
        const auto res = tracker.update(tracks, dets, params.pmb or hold);
        const std::vector<std::int32_t> asg(res.assignment.begin(), res.assignment.end());
        if (asg != ev.out.assignment) { ++rep.assign_mismatches; miss(std::format("cycle {} t={:.2f}s: assignment differs", ev.in.cycle, t_s)); }
        if (res.cand_of_det != ev.out.cand_of_det) { ++rep.cand_mismatches; miss(std::format("cycle {}: candidate ids differ", ev.in.cycle)); }
        bank_observation(frag, ev.in, dets, res, params);

        std::vector<BirthReq> reqs;
        for (std::size_t k = 0; k < res.births.size(); ++k)
        {
            const SliceIn* s = slice_of(ev.in, dets[res.births[k]].slice_index);
            reqs.push_back({res.births[k], s ? s->centroid : Eigen::Vector3f::Zero(), false,
                            k < res.birth_cand_ids.size() ? res.birth_cand_ids[k] : 0});
        }
        std::vector<rc::RecallCand> recall;
        if (not reqs.empty()) for (const auto& r : ev.out.recall) recall.push_back(r.cand());
        const auto decisions = decide_births(frag, reqs, ev.in.polygon, ev.in.has_polygon, recall, params);

        static constexpr const char* kFate[] = {"born", "suppressed", "deferred", "refused"};
        const auto line = [&](const char* who, const BirthRec& b)
        {
            return std::format("{:<6} cycle {:>6} t={:8.2f}s  ({:+.3f},{:+.3f})  {}{}{}", who, ev.in.cycle, t_s, b.c.x(), b.c.y(),
                               kFate[std::clamp(b.fate, 0, 3)], b.new_id ? std::format(" id={}", b.new_id) : "",
                               b.resurrected ? std::format(" resurrect uid={}", b.resurrect_uid) : "");
        };
        for (const auto& b : ev.out.births) { if (b.fate == 0) ++rep.births_live; rep.births.push_back(line("live", b)); }
        bool same = decisions.size() == ev.out.births.size();
        for (std::size_t k = 0; k < decisions.size(); ++k)
        {
            BirthRec b = BirthRec::of(decisions[k]);
            if (b.fate == 0) ++rep.births_replay;
            if (k < ev.out.births.size())
            {
                const auto& l = ev.out.births[k];
                b.new_id = l.new_id;   // the node the live run created for it (replay creates no node)
                same = same and b.det == l.det and std::memcmp(b.c.data(), l.c.data(), sizeof(float) * 3) == 0 and b.fate == l.fate
                       and b.resurrected == l.resurrected and b.resurrect_uid == l.resurrect_uid and b.cand_id == l.cand_id;
            }
            rep.births.push_back(line("replay", b));
        }
        if (not same) { ++rep.birth_mismatches; miss(std::format("cycle {} t={:.2f}s: births differ", ev.in.cycle, t_s)); }
        if (wall_first != 0 and ev.in.pkt_valid) rep.scene_span_s = std::max(rep.scene_span_s, t_s);
    }
    if (not rd.error().empty()) rep.error = "tape: " + rd.error();
    for (const auto& [name, st] : streams)
    {
        rep.engine_results += st->results();
        rep.engine_result_mismatches += st->result_mismatches();
    }
    rep.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

}   // namespace rc::countable::trk
