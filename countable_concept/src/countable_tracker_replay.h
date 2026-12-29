// countable_tracker_replay.h — re-run a recorded tracker tape (countable_tracker_tape.h) through the AGENT's own cycle
// (run_cycle, countable_tracker_cycle.h: the same orchestration, merge sweep, detections, InstanceTracker, bursts and birth
// decisions the agent runs) and the SAME engine (each instance's Model.ReplayDump stream stepped to the point the live tracker saw
// it), on the scene clock, and compare every decision with the live one (TR1).
//
// Per cycle:
//   1. each live instance's engine stream is stepped to its recorded event count (rc::replay::Stepper); its footprint and gate
//      covariance come from the REPLAYED belief, with the recorded localisation-chain variances (review I2); an instance with no
//      dump or not yet initialised keeps the recorded footprint and covariance (counted as `recorded_tracks`); with the SHAPE
//      GATE on (CoreParams::shape_gate, recorded in the tape's params), each replayed track's shape envelope is built from the
//      replayed belief (shape_envelope), as the live track_view builds it; an initialised instance with no usable dump has no
//      solid and gates on its centre only (counted per track-cycle as `shape_centre_only`: a known limit, not silent);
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
// PER INSTANCE (Task 1c; split in two by the final fix C1): each instance carries TWO sticky verdicts, each DIFFERS from the first
// discrepancy of its kind that names it.
//   DECISIONS — a tracker decision that differs on it: a merge it is kept or dropped in, its place in the track order, a detection
//     assigned to it in one run and not the other, a birth that created it. (The birth HOLD is global and names no instance.)
//   VALUES — its stream's live engine results not reproduced bit for bit, or its replayed footprint / gate covariance not equal to
//     the recorded one.
// The split is what two-build mode pairs on (spec decision 7): a changed engine that only moves VALUES is the effect being measured,
// and its tracks stay comparable; a track whose DECISIONS differ followed another history and is scored apart. Each BeliefRow
// carries both verdicts of its instance AS OF THAT ROW (`decisions_reproduced`, `values_reproduced`): every discrepancy found up to
// and including the tape cycle the row describes; the instance's last row therefore carries its final verdicts.
// ReplayReport::differing_decisions / differing_values list the instances that differ at the end. The TAPE-level verdict (verdict())
// is unchanged: any discrepancy of either kind is NOT REPRODUCED / COUNTERFACTUAL, DIFFERS.
// Every mismatch line names the instance (node) ids involved; the lines are not capped.
// INPUTS (final fix I2): missing_dumps = dump files that could not be opened; truncated_dumps = dumps that ended on a read error
// (a truncated or malformed event: the instance falls back to the tape from there); no_dump_instances = initialised instances whose
// tape entry names no dump at all (e.g. a support-bank instance). All three are properties of the TAPE, not of the replaying build.
// BUILD (review I3): the tape names the build that recorded it (ParamsEv.build_id); a replay by another build — or of a v1 tape,
// which names none — is a COUNTERFACTUAL even when every decision agrees; REPRODUCED needs the same build and no difference.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <bit>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "countable_tracker_cycle.h"
#include "countable_answer_script.h"
#include "../../common/ask/belief_history.h"

namespace rc::countable::trk
{

struct ReplayReport
{
    int cycles = 0, cycles_with_dets = 0;
    int births_live = 0, births_replay = 0, birth_mismatches = 0;
    int merges_live = 0, merges_replay = 0, merge_mismatches = 0;
    // the REPLAY's merges, one per dropped instance (tracker_replay --merges-csv; written, never read back by the replay)
    struct MergePair { std::int64_t stamp_ms = 0; std::int64_t cycle = 0; std::uint64_t keep = 0, drop = 0; };
    std::vector<MergePair> merge_pairs;
    int assign_mismatches = 0, cand_mismatches = 0, track_order_mismatches = 0, hold_mismatches = 0;
    int replayed_tracks = 0, recorded_tracks = 0, missing_dumps = 0, truncated_dumps = 0, no_dump_instances = 0;
    // SHAPE GATE (params.shape_gate): track-cycles an initialised instance was offered to association with NO shape envelope (no
    // usable dump, so no replayed solid): those gate on the centre alone, where the live run also tested the shape
    int shape_centre_only = 0;
    // on_belief's rows; the instances' last rows the tape cannot give (see BELIEFS). belief_rows is a SUPERSET of the live track
    // log's rows (the unmeasured rows of barely-born instances, which the live log skips): compare or average on measured == 1 only.
    int belief_rows = 0, dropped_last_rows = 0;
    double max_fp_diff = 0.0, max_cov_diff = 0.0;     // replayed vs recorded instance footprint / gate covariance
    int engine_results = 0, engine_result_mismatches = 0;   // the live ResultEv vs the replayed belief (bit for bit)
    // the camera mask complement (Task 1b): updates whose frame carried one, how many were rebuilt, how many failed the probe guard,
    // how many carry no recorded inputs (a pre-1b dump: never rebuildable)
    int complements = 0, complements_rebuilt = 0, complement_probe_frames = 0, complements_unrecorded = 0;
    // EXISTENCE (Fable step 1 instrument; ExistEv, countable_tracker_tape.h): each recorded existence step re-run through ex::step on
    // the state this replay carries (occupancy, chain, the class's view cells), the class factor's input read from the tape (another
    // channel moves it). frames/looks replayed; value mismatches (L after, bit for bit); state drift (the carried L at a frame's start
    // ≠ the recorded one: an earlier difference propagated, or a set outside the step, e.g. a recall re-seed); removals live / replay
    // and the removal decisions that differ (a DECISION). A tape without the event (older) replays no existence: ex_frames 0.
    int det_rows = 0, det_slices = 0, det_slices_all = 0;   // DETECTION FATES: rows emitted / slices of the class over new-observation cycles
    int ex_frames = 0, ex_looks = 0, ex_value_mismatches = 0, ex_state_drift = 0;
    int ex_removals_live = 0, ex_removals_replay = 0, ex_removal_mismatches = 0;
    std::vector<std::string> removals;                // one line per removal (live and replay, on the scene clock)
    // PER INSTANCE: the instances whose DECISIONS / VALUES verdict is DIFFERS at the end
    std::set<std::uint64_t> differing_decisions, differing_values;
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
               and max_cov_diff == 0.0 and ex_value_mismatches == 0 and ex_state_drift == 0 and ex_removal_mismatches == 0;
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
    bool decisions_reproduced = true; // PER INSTANCE: no DECISION discrepancy names this instance up to this row
    bool values_reproduced = true;    // PER INSTANCE: no VALUE discrepancy names this instance up to this row
    float cx = 0, cy = 0, h = 0, w = 0, d = 0, yaw = 0;
    float var_yaw_marg = 0;           // yaw_marginal_var(): the live log's sd_yaw is its sqrt
    Eigen::Matrix<float, 6, 6> cov = Eigen::Matrix<float, 6, 6>::Zero();
    rc::ask::BeliefHistory history;   // as the live CountableInstance::history (replayed instances only)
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
    // Fable step 1: the merge survivor key's absorbed updates (the replayed belief's; 0 for a recorded one ⇒ the old key order)
    int absorbed_updates() const { return b ? b->absorbed_updates() : 0; }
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
// for a code change to a gate — the teeth check); on_belief: the replayed beliefs (BELIEFS above), one call per row; engine_tweak: a
// test hook that alters an instance's engine params at its seed (a stand-in for a code change to the engine: VALUES only).
inline const char* existence_csv_header()
{ return "t_s,id,node,looked,first,hit,dt,pd,pf,cell,m_cell,unoccluded,frame,own,absent_q,pd_cell,L0,L,in_room,keep_replay,removed_live,stamp_ms,rho,run0,L_pred\n"; }
inline const char* det_csv_header()
{ return "stamp_ms,cycle,det,label,x,y,assigned_id,cand_id,nearest_id,nearest_m,n_nodes\n"; }
// GATE ROWS (replay_tape's on_gate_row): one line per (detection, track) pair with |det - track| <= 1.5 m, on new-observation cycles
inline const char* gate_csv_header()
{ return "stamp_ms,cycle,det,track_id,assigned_live,assigned_replay,z_rejected,has_cov,predicted,e_raw_m,e_pred_m,m2_centre,m2_centre_raw,"
         "shape_applied,shape_t,shape_k,gate,S_xx,S_yy,cost,ok,"
         "gate_mahalanobis,world_fraction,n_pts,t_self,t_out,t_top,t_bot,x_out,x_top,x_bot,v_out,v_top,v_bot,"
         // spec 2026-12-26 one-question §5.0: P(det and track are ONE object), rc::one_or_two(track, seed(det), look \\ det)
         "det_x,det_y,trk_x,trk_y,p_one_seed\n"; }
inline ReplayReport replay_tape(const std::string& tape, std::string dump_dir, const std::string& replay_build, bool verbose = false,
                                const std::function<void(CoreParams&)>& tweak = {},
                                const std::function<void(const BeliefRow&)>& on_belief = {},
                                const std::function<void(std::uint64_t, CountableBeliefParams&)>& engine_tweak = {},
                                // EXISTENCE rows: one CSV line per replayed look (header from existence_csv_header())
                                const std::function<void(const std::string&)>& on_exist_row = {},
                                // DETECTION FATES: one CSV line per detection of a new-observation cycle (header from det_csv_header()),
                                // with the LIVE assignment / candidate from the tape
                                const std::function<void(const std::string&)>& on_det_row = {},
                                // GATE ROWS: pair_gate of every (detection, track) pair within 1.5 m (header from gate_csv_header())
                                const std::function<void(const std::string&)>& on_gate_row = {},
                                // PAIR DUMP: every (detection, track) pair within 1.5 m, with the objects the gate saw (for a diagnostic dump)
                                const std::function<void(const CycleIn&, int, const rc::DetectionView&, const rc::TrackView&)>& on_pair = {},
                                // SCRIPTED ANSWERS (countable_answer_script.h); null: nobody answers, and nothing below differs
                                AnswerScript* script = nullptr)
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
    const auto miss = [&](std::string s) { rep.mismatches.push_back(std::move(s)); };
    // PER INSTANCE: mark an instance's DECISIONS / VALUES as differing (sticky); `ids` joins a list of ids for a mismatch line
    const auto differs = [&](std::uint64_t id) { if (id != 0) rep.differing_decisions.insert(id); };
    const auto differs_value = [&](std::uint64_t id) { if (id != 0) rep.differing_values.insert(id); };
    std::set<std::string> missing_streams;            // dump files that could not be opened (not also counted as truncated)
    std::set<std::uint64_t> no_dump;                  // initialised instances whose tape entry names no dump
    const auto ids = [](const auto& v)
    {
        std::string out = "[";
        for (std::size_t i = 0; i < v.size(); ++i) out += (i ? " " : "") + std::to_string(v[i]);
        return out + "]";
    };
    std::map<std::string, int> engine_mismatch_seen;   // per stream: result mismatches already reported

    // BELIEFS: the previous tape cycle (the one this cycle's snapshot closes), each stream's update count at its last row, each
    // instance's matched_frames at its last row (the tape-only rows' measured flag), and the previous snapshot's instances
    struct PrevCycle { bool valid = false; std::int64_t cycle = 0; std::uint64_t stamp_ms = 0; double t_s = 0.0; };
    struct SnapInst { std::uint64_t id = 0; bool initialized = false; bool replayed = false; std::string node, stream; };
    PrevCycle prev;
    std::map<std::string, int> updates_at_row;
    std::map<std::uint64_t, std::int32_t> matched_at_row;
    std::vector<SnapInst> prev_snap;
    std::vector<std::uint64_t> prev_merge_drop;
    std::map<std::uint64_t, rc::ask::BeliefHistory> histories;   // fed as the live agent feeds them: every measured row, every merge
    const auto emit = [&](BeliefRow row, std::uint64_t id, const std::string& node, bool measured, float rho_cam)
    {
        auto& hist = histories[id];
        if (measured and row.replayed) hist.look(1.0f - rho_cam, {row.w, row.d, row.h, row.cx, row.cy, row.yaw});
        row.history = hist;
        row.node_id = id; row.node = node; row.cycle = prev.cycle; row.t_s = prev.t_s;
        row.measured = measured; row.capture_ms = measured ? prev.stamp_ms : 0;
        row.decisions_reproduced = not rep.differing_decisions.contains(id);
        row.values_reproduced = not rep.differing_values.contains(id);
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

    // EXISTENCE: the carried state per node and the class's pooled view cells (both start empty, as the agent's do)
    struct ExState { rc::exist::ExistenceBelief occ, cls; int run = 0; };
    std::map<std::uint64_t, ExState> exs;
    rc::countable::existence::ClassCells ex_cells;
    std::set<std::uint64_t> ex_gone_replay;           // removed by the replay: excluded from later steps (a counterfactual)
    rc::capture::SceneTime last_scene;
    const auto replay_existence = [&](const rc::countable::existence::FrameRecord& fr)
    {
        namespace ex = rc::countable::existence;
        ++rep.ex_frames;
        const double t = wall_first != 0 ? last_scene.interval_s(wall_first, fr.stamp_ms) : 0.0;
        constexpr float kInf = std::numeric_limits<float>::infinity();
        std::vector<ex::LookIn> looks;
        std::vector<ex::NodeState> nst;
        std::vector<std::size_t> idx;                 // into fr.looks / fr.nodes
        for (std::size_t n = 0; n < fr.looks.size() and n < fr.nodes.size(); ++n)
        {
            const auto& lk = fr.looks[n];
            const auto& nr = fr.nodes[n];
            if (ex_gone_replay.contains(lk.id)) continue;
            auto [it, fresh] = exs.try_emplace(lk.id);
            auto& xs = it->second;
            if (fresh) { xs.occ = rc::exist::ExistenceBelief(nr.L_occ0, kInf); xs.run = nr.run0; }   // birth / recall: the agent's seed
            else if (std::bit_cast<std::uint32_t>(xs.occ.logodds()) != std::bit_cast<std::uint32_t>(nr.L_occ0) or xs.run != nr.run0)
            {
                if (rep.ex_state_drift++ == 0 or verbose)
                    miss(std::format("t={:.2f}s existence: {} ({}) carried L {} run {} / recorded L {} run {} at the step's start",
                                     t, lk.id, lk.node, xs.occ.logodds(), xs.run, nr.L_occ0, nr.run0));
                differs_value(lk.id);
            }
            xs.cls = rc::exist::ExistenceBelief(nr.L_cls0, kInf);   // the class factor's other channel, as recorded
            looks.push_back(lk);
            AnswerScript::Inst* an = script ? script->find(lk.id) : nullptr;
            const bool said_ex = an and an->answers.has(rc::ask::Asked::existence), said_cls = an and an->answers.has(rc::ask::Asked::cls);
            if (said_ex) xs.occ = an->existence;
            if (said_cls) xs.cls = an->class_belief;
            nst.push_back({&xs.occ, &xs.cls, &xs.run, nr.label_in_occupancy, nr.label_prior_L, said_ex, said_cls});
            idx.push_back(n);
        }
        const ex::Params prm{fr.hazard, fr.gate_chi2, fr.R2, &params.look_acf};
        const auto res = ex::step(looks, nst, ex_cells, prm, fr.poly);
        rep.ex_looks += int(std::ranges::count_if(looks, [](const auto& l) { return l.looked; }));
        for (std::size_t k = 0; k < looks.size(); ++k)
        {
            const auto& lk = looks[k];
            const auto& nr = fr.nodes[idx[k]];
            const auto& xs = exs.at(lk.id);
            if (script and lk.looked) if (auto* an = script->find(lk.id)) weigh_existence(*an, lk.cell, res[k].look_llr);
            if (std::bit_cast<std::uint32_t>(xs.occ.logodds()) != std::bit_cast<std::uint32_t>(nr.L_occ1)
                or std::bit_cast<std::uint32_t>(xs.cls.logodds()) != std::bit_cast<std::uint32_t>(nr.L_cls1))
            {
                if (rep.ex_value_mismatches++ == 0 or verbose)
                    miss(std::format("t={:.2f}s existence: {} ({}) L after {} / live {} (class {} / {})", t, lk.id, lk.node,
                                     xs.occ.logodds(), nr.L_occ1, xs.cls.logodds(), nr.L_cls1));
                differs_value(lk.id);
            }
            const bool live_rm = std::ranges::contains(fr.removed, lk.id);
            if (on_exist_row)
                on_exist_row(std::format("{:.3f},{},{},{:d},{:d},{:d},{},{},{},{},{},{},{},{},{},{},{},{},{},{:d},{:d},{},{},{},{}\n", t, lk.id, lk.node,
                                         lk.looked, lk.first, lk.hit, lk.dt, lk.pd, lk.pf, lk.cell, lk.m_cell, lk.unoccluded, lk.frame,
                                         res[k].own, res[k].absent_q, res[k].pd_cell, res[k].L0, res[k].L, res[k].in_room, res[k].keep,
                                         live_rm, fr.stamp_ms, res[k].rho, res[k].run0, res[k].L_pred));
            const bool rep_rm = lk.looked and not res[k].keep;
            if (live_rm) { ++rep.ex_removals_live; rep.removals.push_back(std::format("live    t={:.2f}s remove {} ({}) L {:.2f} in-room {:.2f}", t, lk.id, lk.node, nr.L_occ1, nr.in_room)); }
            if (rep_rm)
            {
                ++rep.ex_removals_replay;
                ex_gone_replay.insert(lk.id);
                rep.removals.push_back(std::format("replay  t={:.2f}s remove {} ({}) L {:.2f} in-room {:.2f}", t, lk.id, lk.node, res[k].L, res[k].in_room));
            }
            if (live_rm != rep_rm)
            {
                ++rep.ex_removal_mismatches;
                differs(lk.id);
                miss(std::format("t={:.2f}s existence: {} ({}) removed by {} only", t, lk.id, lk.node, live_rm ? "the live run" : "the replay"));
            }
        }
    };

    while (rd.next(e))
    {
        if (const auto* xe = std::get_if<ExistEv>(&e)) { replay_existence(xe->rec); continue; }
        auto* evp = std::get_if<CycleEv>(&e);
        if (not evp) continue;
        CycleEv& rec = *evp;
        ++rep.cycles;
        const rc::capture::SceneTime scene = rec.scene.scene();
        last_scene = scene;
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
            if (ri.initialized and ri.dump.empty()) no_dump.insert(ri.id);
            if (ri.initialized and not ri.dump.empty())
            {
                const std::string name = fs::path(ri.dump).filename().string();
                auto& sp = streams[name];
                if (not sp)
                {
                    sp = std::make_unique<rc::replay::Stepper>();
                    if (engine_tweak) sp->on_seed = [&engine_tweak, id = ri.id](rc::replay::SeedEv& s) { engine_tweak(id, s.params); };
                    if (not sp->open((fs::path(dump_dir) / name).string()))
                    {
                        ++rep.missing_dumps;
                        missing_streams.insert(name);
                        miss("missing dump " + name);
                    }
                }
                if (sp->reader().error().empty() and sp->advance_to(ri.dump_events) and sp->seeded())
                {
                    if (int& seen = engine_mismatch_seen[name]; sp->result_mismatches() > seen)
                    {   // the stream's live engine results stopped reproducing: name the instance (once per new mismatch count)
                        differs_value(ri.id);
                        miss(std::format("cycle {} t={:.2f}s: instance {} ({}): {} engine result(s) not reproduced bit for bit "
                                         "(dump {})", rec.in.cycle, t_s, ri.id, ri.node, sp->result_mismatches() - seen, name));
                        seen = sp->result_mismatches();
                    }
                    const auto& s = sp->belief().state();
                    r.model.s = {s.cx, s.cy, s.w, s.h, s.yaw};
                    r.ai2_belief.b = &sp->belief();
                    replayed = true;
                }
            }
            // PER INSTANCE before the row: the footprint compared here IS the belief the row reports (the end of the previous cycle)
            if (replayed)
            {
                ++rep.replayed_tracks;
                const double dfp = detail::fp_diff(ri.fp, r.model.s);
                rep.max_fp_diff = std::max(rep.max_fp_diff, dfp);
                const Eigen::Matrix2f c = track_cov(r.ai2_belief, r.chain_cov_xx, r.chain_cov_yy);
                const double dcov = double((c - ri.cov).cwiseAbs().maxCoeff());
                rep.max_cov_diff = std::max(rep.max_cov_diff, dcov);
                if ((dfp != 0.0 or dcov != 0.0) and not rep.differing_values.contains(ri.id))
                {   // the first time only (it repeats every cycle after)
                    differs_value(ri.id);
                    miss(std::format("cycle {} t={:.2f}s: instance {} ({}): replayed footprint/gate covariance differs from the tape "
                                     "(|fp| {:.3g}, |cov| {:.3g})", rec.in.cycle, t_s, ri.id, ri.node, dfp, dcov));
                }
            }
            else ++rep.recorded_tracks;
            // BELIEFS: this snapshot closes the previous cycle's engine step (a snapshot with no previous cycle has no row)
            SnapInst si{ri.id, ri.initialized, replayed, ri.node, ri.dump.empty() ? std::string{} : fs::path(ri.dump).filename().string()};
            if (prev.valid and ri.initialized)
            {
                std::int32_t& mf = matched_at_row[ri.id];
                const bool mf_grew = ri.matched_frames > mf;
                mf = ri.matched_frames;
                if (replayed)
                {
                    auto& sp = *streams.at(si.stream);
                    const bool measured = absorbed(si.stream, sp);
                    const float rho = sp.take_rho_cam();
                    emit(detail::belief_row(sp.belief()), ri.id, ri.node, measured, rho);
                    if (script)
                    {
                        script->cycle_end(ri.id, ri.node, sp.belief_mut(), histories[ri.id], measured, rho,
                                          {prev.cycle, prev.stamp_ms, rec.in.room_id, prev.t_s, params.concept_class}, params);
                        const auto& s = sp.belief().state();
                        r.model.s = {s.cx, s.cy, s.w, s.h, s.yaw};
                    }
                }
                else emit(detail::recorded_row(ri.fp), ri.id, ri.node, mf_grew, 1.0f);
            }
            snap.push_back(std::move(si));
            if (script and script->gone.contains(ri.id)) continue;
            insts.v.emplace_back(ri.id, r);
        }

        // 2. the agent's cycle, with the replay's hooks
        struct Hooks
        {
            detail::Ordered& insts;
            const CycleEv& rec;
            const CoreParams& p;
            int& centre_only;
            std::map<std::uint64_t, rc::ask::BeliefHistory>& histories;
            AnswerScript* script = nullptr;
            const rc::InstanceTracker* tracker = nullptr;
            const std::function<void(const std::string&)>* on_gate_row = nullptr;
            const std::function<void(const CycleIn&, int, const rc::DetectionView&, const rc::TrackView&)>* on_pair = nullptr;
            std::vector<InstIn> snapshot() { return rec.insts; }
            std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>& last, float area)
            {
                return merge_sweep(insts, last, area, p, [&](std::uint64_t keep, std::uint64_t drop, float)
                {
                    histories[keep].absorb(histories[drop]); histories[keep].merged_birth();
                    if (script) script->merged(keep, drop, histories);
                    insts.erase(drop);
                });
            }
            bool denied(const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm) const
            { return script and is_denied(script->denials, script->room_name(rec.in.room_id), d, look, mm, p); }
            // explain before birth (CoreParams::one_question): the merge's answer for this track against the detection as a seed
            double p_one(const rc::TrackView& t, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm)
            {
                const auto it = insts.find(t.id);
                return it == insts.end() ? std::numeric_limits<double>::quiet_NaN() : p_one_seed(merge_track(it->second, p), d, look, mm, p);
            }
            std::vector<rc::TrackView> tracks()
            {
                std::vector<rc::TrackView> t;
                for (const auto& [id, r] : insts.v)
                {
                    rc::TrackView v = track_view(id, r, p.shape_envelope_bbox);
                    // the SHAPE GATE's believed solid, from the REPLAYED belief (the BeliefView carries no solid of its own, so
                    // track_view leaves it unset); an instance with no usable dump has no belief and gates on its centre only
                    if (r.ai2_initialized and r.ai2_belief.b != nullptr) v.shape = shape_envelope(*r.ai2_belief.b, v.cov, p.shape_envelope_bbox);
                    else if (r.ai2_initialized and p.shape_gate) ++centre_only;
                    t.push_back(std::move(v));
                }
                return t;
            }
            void on_hold(bool) {}
            void on_tracked(const CycleIn& in, const std::vector<rc::DetectionView>& dets, const rc::TrackerResult& res,
                            const std::vector<rc::TrackView>& tracks)
            {
                if (tracker == nullptr or not in.new_observation or not in.pkt_valid) return;
                if (on_pair != nullptr and *on_pair)
                    for (std::size_t d = 0; d < dets.size(); ++d)
                        for (const auto& tv : tracks)
                            if ((dets[d].xy - tv.xy).norm() <= 1.5f) (*on_pair)(in, int(d), dets[d], tv);
                if (on_gate_row == nullptr or not *on_gate_row) return;
                // §5.0: the merge's own model and the track as the merge sees it; the detection as a seed (seed_merge_track);
                // the look = this cycle's other detections (the seed already carries d)
                const rc::MergeModel mm = merge_model(p, merge_room_area(in));
                for (std::size_t d = 0; d < dets.size(); ++d)
                {
                    std::vector<Eigen::Vector2f> look;
                    for (std::size_t o = 0; o < dets.size(); ++o) if (o != d) look.push_back(dets[o].xy);
                    std::uint64_t live = 0;
                    if (d < rec.out.assignment.size() and rec.out.assignment[d] >= 0
                        and std::size_t(rec.out.assignment[d]) < rec.out.track_ids.size())
                        live = rec.out.track_ids[std::size_t(rec.out.assignment[d])];
                    for (std::size_t t = 0; t < tracks.size(); ++t)
                    {
                        const auto g = tracker->pair_gate(dets[d], tracks[t]);
                        if (not (g.e_raw_m <= 1.5f)) continue;
                        const bool rep = d < res.assignment.size() and res.assignment[d] == int(t);
                        double p1 = std::numeric_limits<double>::quiet_NaN();
                        if (const auto it = insts.find(tracks[t].id); it != insts.end())
                            p1 = p_one_seed(merge_track(it->second, p), dets[d], look, mm, p);
                        (*on_gate_row)(std::format("{},{},{},{},{:d},{:d},{:d},{:d},{:d},{},{},{},{},{:d},{},{},{},{},{},{},{:d},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                            in.stamp_ms, in.cycle, d, tracks[t].id, live == tracks[t].id, rep, g.z_rejected, g.has_cov, g.predicted,
                            g.e_raw_m, g.e_pred_m, g.m2_centre, g.m2_centre_raw, g.shape_applied, g.shape_t, g.shape_k, g.gate,
                            g.S_xx, g.S_yy, g.cost, g.ok, g.gate_mahalanobis, g.world_fraction, g.n_pts, g.t_self, g.t_out,
                            g.t_top, g.t_bot, g.x_out, g.x_top, g.x_bot, g.v_out, g.v_top, g.v_bot)
                            + std::format(",{},{},{},{},{}\n", dets[d].xy.x(), dets[d].xy.y(), tracks[t].xy.x(), tracks[t].xy.y(), p1));
                    }
                }
            }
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
        } hooks{insts, rec, params, rep.shape_centre_only, histories, script, &st.tracker, &on_gate_row, &on_pair};
        const CycleEv got = run_cycle(st, rec.in, params, scene, hooks, not verbose);
        if (script)
        {
            for (const auto& b : got.out.births) if (b.fate == 0) script->birth({b.c.x(), b.c.y()}, rec.in.room_id);
            // the tape goes on with the LIVE run's instances: a merge it made and the replay did not, and an object it bore on a denied place
            for (std::size_t k = 0; k < rec.out.merge_drop.size() and k < rec.out.merge_keep.size(); ++k)
                if (not std::ranges::contains(got.out.merge_drop, rec.out.merge_drop[k])) script->merged(rec.out.merge_keep[k], rec.out.merge_drop[k], histories);
            const rc::MergeModel mm = merge_model(params, merge_room_area(rec.in));
            for (const auto& b : rec.out.births)
            {
                rc::DetectionView d; d.xy = {b.c.x(), b.c.y()};
                if (b.new_id != 0 and is_denied(script->denials, script->room_name(rec.in.room_id), d, {}, mm, params)) script->gone.insert(b.new_id);
            }
        }
        if (not st.last_dets_xy.empty()) ++rep.cycles_with_dets;
        if (on_det_row and rec.in.new_observation and rec.in.pkt_valid)
        {   // the detections as run_cycle built them (same function, same input); det = index into them, as rec.out.assignment
            const auto dets = build_detections(rec.in, params, true);
            // det_slices: the class's slices build_detections admits (support, fit, ZED not ricoh); det_slices_all: every class slice
            for (const auto& sl : rec.in.slices)
                if (sl.label == params.concept_class)
                {
                    ++rep.det_slices_all;
                    if (sl.support_ok and sl.may_fit and not (sl.depth_var > 0.0f)) ++rep.det_slices;
                }
            for (std::size_t d = 0; d < dets.size(); ++d)
            {
                const SliceIn* sl = nullptr;
                for (const auto& s : rec.in.slices) if (s.index == dets[d].slice_index) { sl = &s; break; }
                const float x = dets[d].xy.x(), y = dets[d].xy.y();
                std::uint64_t assigned = 0, cand = 0, near_id = 0;
                if (d < rec.out.assignment.size() and rec.out.assignment[d] >= 0
                    and std::size_t(rec.out.assignment[d]) < rec.out.track_ids.size())
                    assigned = rec.out.track_ids[std::size_t(rec.out.assignment[d])];
                if (d < rec.out.cand_of_det.size()) cand = rec.out.cand_of_det[d];
                double near_m = std::numeric_limits<double>::quiet_NaN();
                int n_nodes = 0;
                for (const auto& ri : rec.insts)
                {
                    if (not ri.initialized) continue;
                    ++n_nodes;
                    const double dm = std::hypot(double(ri.fp.cx) - x, double(ri.fp.cy) - y);
                    if (std::isnan(near_m) or dm < near_m) { near_m = dm; near_id = ri.id; }
                }
                ++rep.det_rows;
                on_det_row(std::format("{},{},{},{},{},{},{},{},{},{},{}\n", rec.in.stamp_ms, rec.in.cycle, d, sl ? sl->label : std::string{},
                                       x, y, assigned, cand, near_id, near_m, n_nodes));
            }
        }

        // 3. compare
        rep.merges_live += int(rec.out.merge_drop.size());
        rep.merges_replay += int(got.out.merge_drop.size());
        for (std::size_t k = 0; k < got.out.merge_drop.size() and k < got.out.merge_keep.size(); ++k)
            rep.merge_pairs.push_back({std::int64_t(rec.in.stamp_ms), std::int64_t(rec.in.cycle), got.out.merge_keep[k], got.out.merge_drop[k]});
        if (got.out.merge_keep != rec.out.merge_keep or got.out.merge_drop != rec.out.merge_drop)
        {
            ++rep.merge_mismatches;
            // every instance kept (or dropped) in one run's merges and not in the other's
            const auto either = [&](const std::vector<std::uint64_t>& a, const std::vector<std::uint64_t>& b)
            {
                for (const auto id : a) if (not std::ranges::contains(b, id)) differs(id);
                for (const auto id : b) if (not std::ranges::contains(a, id)) differs(id);
            };
            either(rec.out.merge_keep, got.out.merge_keep);
            either(rec.out.merge_drop, got.out.merge_drop);
            miss(std::format("cycle {} t={:.2f}s: merges differ: live keep {} drop {} / replay keep {} drop {}", rec.in.cycle, t_s,
                             ids(rec.out.merge_keep), ids(rec.out.merge_drop), ids(got.out.merge_keep), ids(got.out.merge_drop)));
        }
        if (got.out.track_ids != rec.out.track_ids)
        {
            ++rep.track_order_mismatches;
            const std::size_t n = std::max(got.out.track_ids.size(), rec.out.track_ids.size());
            for (std::size_t k = 0; k < n; ++k)
            {
                const std::uint64_t l = k < rec.out.track_ids.size() ? rec.out.track_ids[k] : 0;
                const std::uint64_t g = k < got.out.track_ids.size() ? got.out.track_ids[k] : 0;
                if (l != g) { differs(l); differs(g); }
            }
            miss(std::format("cycle {} t={:.2f}s: track set/order differs: live {} / replay {}", rec.in.cycle, t_s,
                             ids(rec.out.track_ids), ids(got.out.track_ids)));
        }
        if (got.out.assignment != rec.out.assignment)
        {
            ++rep.assign_mismatches;
            // per detection: the track id it went to in each run (0 = none)
            const auto tid = [](const CycleOut& o, std::size_t d) -> std::uint64_t
            {
                if (d >= o.assignment.size() or o.assignment[d] < 0 or std::size_t(o.assignment[d]) >= o.track_ids.size()) return 0;
                return o.track_ids[std::size_t(o.assignment[d])];
            };
            std::string dets;
            const std::size_t n = std::max(got.out.assignment.size(), rec.out.assignment.size());
            for (std::size_t d = 0; d < n; ++d)
            {
                const std::uint64_t l = tid(rec.out, d), g = tid(got.out, d);
                if (l == g) continue;
                differs(l); differs(g);
                dets += std::format(" det {}: live {} / replay {};", d, l ? std::to_string(l) : "none", g ? std::to_string(g) : "none");
            }
            miss(std::format("cycle {} t={:.2f}s: assignment differs:{}", rec.in.cycle, t_s, dets));
        }
        if (got.out.cand_of_det != rec.out.cand_of_det)
        {   // birth candidates, not instances (an instance a candidate becomes is named by the births line)
            ++rep.cand_mismatches;
            miss(std::format("cycle {} t={:.2f}s: candidate ids per detection differ: live {} / replay {} (candidates, not instances)",
                             rec.in.cycle, t_s, ids(rec.out.cand_of_det), ids(got.out.cand_of_det)));
        }
        if (got.out.hold != rec.out.hold)
        {
            ++rep.hold_mismatches;
            miss(std::format("cycle {} t={:.2f}s: birth hold differs (live {} / replay {}; global, names no instance)", rec.in.cycle, t_s,
                             rec.out.hold, got.out.hold));
        }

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
        if (not same)
        {
            ++rep.birth_mismatches;
            std::vector<std::uint64_t> live_ids, rep_ids;
            for (const auto& b : rec.out.births) if (b.new_id) live_ids.push_back(b.new_id);
            for (const auto& b : got.out.births) if (b.new_id) rep_ids.push_back(b.new_id);
            for (const auto id : live_ids) differs(id);   // the instance the live birth created (a replay birth reuses the live id)
            for (const auto id : rep_ids) differs(id);
            miss(std::format("cycle {} t={:.2f}s: births differ: live {} birth(s), new ids {} / replay {} birth(s), new ids {}",
                             rec.in.cycle, t_s, rec.out.births.size(), ids(live_ids), got.out.births.size(), ids(rep_ids)));
        }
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
            if (int& seen = engine_mismatch_seen[p.stream]; sp.result_mismatches() > seen)
            {
                differs_value(p.id);
                miss(std::format("end of tape: instance {} ({}): {} engine result(s) not reproduced bit for bit (dump {})", p.id, p.node,
                                 sp.result_mismatches() - seen, p.stream));
                seen = sp.result_mismatches();
            }
            emit(detail::belief_row(sp.belief()), p.id, p.node, absorbed(p.stream, sp), sp.take_rho_cam());
        }
    for (const auto& [name, sp] : streams)
    {
        rep.engine_results += sp->results();
        rep.engine_result_mismatches += sp->result_mismatches();
        rep.complements += sp->complements();
        rep.complements_rebuilt += sp->complements_rebuilt();
        rep.complement_probe_frames += sp->complement_probe_frames();
        rep.complements_unrecorded += sp->complements_unrecorded();
        // a dump that opened and later ended on a read error (truncated / malformed): the instance fell back to the tape from there
        if (not missing_streams.contains(name) and not sp->reader().error().empty())
        {
            ++rep.truncated_dumps;
            miss("truncated dump " + name + ": " + sp->reader().error());
        }
    }
    rep.no_dump_instances = int(no_dump.size());
    rep.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return rep;
}

}   // namespace rc::countable::trk
