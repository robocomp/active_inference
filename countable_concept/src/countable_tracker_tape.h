// countable_tracker_tape.h — the tracker tape (TR1): every input the instance lifecycle's decisions read, one record per tracker
// cycle, so tools/replay/tracker_replay.cpp can re-run birth / association / merge on the scene clock through the SAME code
// (countable_tracker_core.h) and the SAME engine (each instance's Model.ReplayDump stream, countable_replay.h).
//
// File: `etc/replay/tracker_<class>_<run>.bin`, written when Model.ReplayDump is on (beside the per-instance dumps).
//   header : 8 bytes magic "RCTRACK\0", u32 version
//   events : u32 event type, u64 payload length, payload — the replay dump's NAMED-record encoding (countable_replay.h): a field
//            the reader lacks is skipped, a field the dump lacks keeps its default, so a tape stays readable after a struct
//            gains or loses a member. Bump kTapeVersion only when a field's MEANING or UNIT changes.
//   ParamsEv once at the start (the class config the decisions read), then one CycleEv per tracker call:
//     in     — the packet (valid, frame id, capture stamp, new observation), the room (id, outline), the foreign claims of the
//              previous tick, and every slice of the class with its points and the graph-dependent numbers (admissibility,
//              self-body world fraction, room-envelope support, residual mass);
//     scene  — the scene-time mapping the tracker weighed the looks with (SceneTime incl. the sim-clock samples);
//     insts  — the live instances BEFORE the merge, in the agent's map order: id, node, its replay dump and how many events the
//              dump held at this moment (the replay steps the engine to exactly that point), the footprint and the gate
//              covariance the live run used (for the replay's self-check), matched frames (the merge's tie-break);
//     out    — what the live cycle decided: merges, the tracks' order, the assignment, the candidate each detection fed, the
//              births with their fates and node ids, and the ltom recall candidates offered on a birth cycle.
//   ExistEv (event 3, 2026-12-20, Fable step 1 instrument) once per evaluated mask frame, after that tick's CycleEv: the existence
//     step's inputs (each node's look geometry, countable_existence_step.h LookIn), every node's existence state before and after,
//     and the removals. tracker_replay re-runs ex::step on them and re-decides every existence removal. An older tape has none
//     (the reader skips unknown event types; an older reader skips this one).
// A repeated packet (same frame id as the previous cycle) omits the slices' points (points_repeat); the reader restores them.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "countable_replay.h"         // the named-record encoding (rc::replay::detail)
#include "countable_tracker_core.h"   // the recorded structs
#include "countable_existence_step.h"  // ExistEv: the existence step's FrameRecord (Fable step 1 instrument)

namespace rc::exclusion
{
template <class V> void fields(V& v, Claim& x) { v("node", x.node); v("id", x.id); v("fp", x.fp); v("z0", x.z0); v("z1", x.z1); }
}
namespace rc::geom
{
template <class V> void fields(V& v, Footprint& x) { v("cx", x.cx); v("cy", x.cy); v("w", x.w); v("h", x.h); v("yaw", x.yaw); }
}
namespace rc::capture
{
template <class V> void fields(V& v, LookAcf& x)
{
    v("t_s", x.t_s); v("r", x.r); v("r_inf", x.r_inf); v("pooled", x.pooled); v("nominal_s", x.nominal_s); v("rj", x.rj);
    v("A", x.A); v("B", x.B);
}
template <class V> void fields(V& v, SimClockRate::Samples& x)
{ v("wall0", x.wall0); v("wall1", x.wall1); v("sim0", x.sim0); v("sim1", x.sim1); v("n", x.n); }
}

namespace rc::countable::support
{
// OF1 Task 8: a support candidate on the tape. Kind is an enum (not a raw field of the encoding): it travels as its int32 value —
// the encoder reads `k` from x.kind, the decoder writes `k` and then x.kind from it (fields() is called once per direction).
template <class V> void fields(V& v, Candidate& x)
{
    std::int32_t k = static_cast<std::int32_t>(x.kind);
    v("kind", k);
    x.kind = static_cast<Kind>(k);
    v("id", x.id); v("top_mean", x.top_mean); v("top_var", x.top_var); v("centre", x.centre); v("yaw", x.yaw);
    v("half_extent", x.half_extent); v("round", x.round); v("prior", x.prior); v("xy_cov", x.xy_cov);
}
}

namespace rc::countable::trk
{
inline constexpr char          kTapeMagic[8] = {'R', 'C', 'T', 'R', 'A', 'C', 'K', '\0'};
// v2 (TR1 round 1): ParamsEv carries the recording build's id (build_id; a v1 tape has none ⇒ unknown build), InstIn the
// localisation chain's variances (chain_xx/yy; v1 ⇒ 0, exact on the persistent path). v1 tapes stay readable.
// v3 (BB2): SliceIn carries frame_weight ∈ [0,1], the continuous birth weight, in place of the binary `admissible` (a v1/v2 tape
// still carries `admissible`; frame_weight reads -1 and the core uses 1/0, exactly what that build decided).
inline constexpr std::uint32_t kTapeVersion  = 3;

struct SceneSnap
{
    std::int32_t mode = 0;   // SceneTime::Mode
    std::uint32_t epoch = 0;
    std::uint64_t now_wall = 0;
    rc::capture::SimClockRate::Samples rate;
    static SceneSnap of(const rc::capture::SceneTime& s)
    { return {static_cast<std::int32_t>(s.mode), s.epoch, s.now_wall, s.rate.samples()}; }
    rc::capture::SceneTime scene() const
    {
        rc::capture::SceneTime s;
        s.mode = static_cast<rc::capture::SceneTime::Mode>(mode);
        s.epoch = epoch;
        s.now_wall = now_wall;
        s.rate.restore(rate);
        return s;
    }
};

struct InstIn
{
    std::uint64_t id = 0;
    std::string   node;
    std::string   dump;                  // its Model.ReplayDump stream ("" = none)
    std::uint64_t dump_events = 0;       // events in that stream when this cycle's tracker ran
    bool          initialized = false;   // ai2_initialized
    std::int32_t  matched_frames = 0;
    rc::geom::Footprint fp;              // model.state() (cx, cy, w, h, yaw): the merge's footprint and the track centre
    Eigen::Matrix2f cov = Eigen::Matrix2f::Zero();   // track_xy_cov: the association gate's P
    float chain_xx = 0.0f, chain_yy = 0.0f;          // inst.chain_cov_xx/yy (review I2): the gate's chain share when not persistent
};

struct RecallRec
{
    std::uint64_t uid = 0;
    Eigen::Vector2f mu = Eigen::Vector2f::Zero();
    Eigen::Matrix2f cov = Eigen::Matrix2f::Zero();
    float log_prior = 0.0f;
    std::int32_t n = 0;
    std::string colour_name;
    float colour_prob = 0.0f;
    std::uint64_t same_as_uid = 0;
    float same_as_prob = 0.0f;
    static RecallRec of(const rc::RecallCand& r)
    { return {r.cand.uid, r.cand.mu, r.cand.cov, r.cand.log_prior, r.n, r.colour_name, r.colour_prob, r.same_as_uid, r.same_as_prob}; }
    rc::RecallCand cand() const
    {
        rc::RecallCand r;
        r.cand = {uid, mu, cov, log_prior};
        r.n = n; r.colour_name = colour_name; r.colour_prob = colour_prob; r.same_as_uid = same_as_uid; r.same_as_prob = same_as_prob;
        return r;
    }
};

struct BirthRec
{
    std::int32_t det = -1;
    Eigen::Vector3f c = Eigen::Vector3f::Zero();
    bool pmb = false;
    std::uint64_t cand_id = 0;
    std::int32_t fate = 0;               // BirthFate
    bool span_dropped = false;
    float burst_plaus = -1.0f;
    std::int32_t burst_pts = 0, burst_obs = 0;
    bool resurrected = false;
    std::uint64_t resurrect_uid = 0;
    std::int32_t resurrect_n = 0;
    float resurrect_p = 0.0f;
    std::uint64_t new_id = 0;            // the node the live run created (0: refused / not created)
    static BirthRec of(const BirthDecision& d)
    {
        BirthRec r;
        r.det = d.req.det; r.c = d.req.c; r.pmb = d.req.pmb; r.cand_id = d.req.cand_id;
        r.fate = static_cast<std::int32_t>(d.fate); r.span_dropped = d.burst_span_dropped; r.burst_plaus = d.burst_plaus;
        if (d.burst) { r.burst_pts = static_cast<std::int32_t>(d.burst->pts.size()); r.burst_obs = d.burst->n_obs; }
        if (d.resurrect) { r.resurrected = true; r.resurrect_uid = d.resurrect->uid; r.resurrect_n = d.resurrect->n; r.resurrect_p = d.resurrect_p; }
        return r;
    }
};

struct CycleOut
{
    std::vector<std::uint64_t> merge_keep, merge_drop;
    std::vector<std::uint64_t> track_ids;     // the tracks given to the tracker, in order
    std::vector<std::int32_t>  assignment;    // per detection: index into track_ids (−1 = none)
    std::vector<std::uint64_t> cand_of_det;   // per detection: the birth candidate it fed (0 = none)
    bool hold = false;
    std::vector<BirthRec>  births;
    std::vector<RecallRec> recall;            // the ltom recall candidates offered (birth cycles only)
};

struct ParamsEv { std::string agent; std::int64_t run = 0; CoreParams params; std::string build_id; };   // build_id: git sha[-dirty]
struct CycleEv  { CycleIn in; SceneSnap scene; bool points_repeat = false; std::vector<InstIn> insts; CycleOut out; };

template <class V> void fields(V& v, CoreParams& x)
{
    v("concept_class", x.concept_class);
    v("gate_mahalanobis", x.gate_mahalanobis); v("gate_fallback_m", x.gate_fallback_m); v("detection_noise_m", x.detection_noise_m);
    v("birth_frames", x.birth_frames); v("birth_min_sep_m", x.birth_min_sep_m); v("look_acf", x.look_acf);
    v("birth_fusion", x.birth_fusion); v("birth_fusion_gain", x.birth_fusion_gain); v("birth_fusion_mass_ref", x.birth_fusion_mass_ref);
    v("filter_enabled", x.filter_enabled); v("filter_log", x.filter_log); v("pmb", x.pmb); v("self_body", x.self_body);
    v("shape_gate", x.shape_gate); v("shape_edge_var", x.shape_edge_var);   // spec 2026-12-14 rev 1; absent ⇒ off
    v("shape_envelope_bbox", x.shape_envelope_bbox);   // spec 2026-12-25 §5; absent ⇒ off
    v("one_question", x.one_question);   // spec 2026-12-26 one-question §4.1; absent ⇒ off
    v("plaus", x.plaus);
    v("periph_ref", x.periph_ref); v("absence_range_ref_m", x.absence_range_ref_m); v("absence_range_power", x.absence_range_power);
    v("birth_width_m", x.birth_width_m); v("birth_depth_m", x.birth_depth_m); v("band_z0", x.band_z0); v("band_z1", x.band_z1);
    v("frag_enabled", x.frag_enabled); v("frag_cell_m", x.frag_cell_m); v("frag_max_pts", x.frag_max_pts);
    v("frag_delta_ms", x.frag_delta_ms); v("admit_plausibility", x.admit_plausibility);
    v("prior_footprint_m", x.prior_footprint_m); v("prior_depth_m", x.prior_depth_m);
    v("recall_pi_move", x.recall_pi_move); v("recall_log_prior_new", x.recall_log_prior_new);
    v("merge_overlap", x.merge_overlap); v("merge_clutter_rate", x.merge_clutter_rate);
    v("merge_split_prob", x.merge_split_prob); v("merge_log_prior_two", x.merge_log_prior_two);   // RO5 r2; an older tape lacks them (0)
}
template <class V> void fields(V& v, SliceIn& x)
{
    v("index", x.index); v("label", x.label); v("confidence", x.confidence); v("range", x.range); v("depth_var", x.depth_var);
    v("support_ok", x.support_ok); v("may_fit", x.may_fit); v("centroid", x.centroid); v("points", x.points);
    v("admissible", x.admissible); v("frame_weight", x.frame_weight); v("world_fraction", x.world_fraction); v("interior_support", x.interior_support);
    v("residual_mass", x.residual_mass);
}
template <class V> void fields(V& v, CycleIn& x)
{
    v("cycle", x.cycle); v("pkt_valid", x.pkt_valid); v("frame_id", x.frame_id); v("stamp_ms", x.stamp_ms);
    v("new_observation", x.new_observation); v("room_id", x.room_id); v("has_polygon", x.has_polygon); v("recall_known", x.recall_known); v("polygon", x.polygon);
    v("claims", x.claims); v("slices", x.slices);
    v("support_cands", x.support_cands); v("room_area_m2", x.room_area_m2);   // OF1 Task 8 (older tapes: missing ⇒ empty, 0)
}
template <class V> void fields(V& v, SceneSnap& x) { v("mode", x.mode); v("epoch", x.epoch); v("now_wall", x.now_wall); v("rate", x.rate); }
template <class V> void fields(V& v, InstIn& x)
{
    v("id", x.id); v("node", x.node); v("dump", x.dump); v("dump_events", x.dump_events); v("initialized", x.initialized);
    v("matched_frames", x.matched_frames); v("fp", x.fp); v("cov", x.cov); v("chain_xx", x.chain_xx); v("chain_yy", x.chain_yy);
}
template <class V> void fields(V& v, RecallRec& x)
{
    v("uid", x.uid); v("mu", x.mu); v("cov", x.cov); v("log_prior", x.log_prior); v("n", x.n); v("colour_name", x.colour_name);
    v("colour_prob", x.colour_prob); v("same_as_uid", x.same_as_uid); v("same_as_prob", x.same_as_prob);
}
template <class V> void fields(V& v, BirthRec& x)
{
    v("det", x.det); v("c", x.c); v("pmb", x.pmb); v("cand_id", x.cand_id); v("fate", x.fate); v("span_dropped", x.span_dropped);
    v("burst_plaus", x.burst_plaus); v("burst_pts", x.burst_pts); v("burst_obs", x.burst_obs); v("resurrected", x.resurrected);
    v("resurrect_uid", x.resurrect_uid); v("resurrect_n", x.resurrect_n); v("resurrect_p", x.resurrect_p); v("new_id", x.new_id);
}
template <class V> void fields(V& v, CycleOut& x)
{
    v("merge_keep", x.merge_keep); v("merge_drop", x.merge_drop); v("track_ids", x.track_ids); v("assignment", x.assignment);
    v("cand_of_det", x.cand_of_det); v("hold", x.hold); v("births", x.births); v("recall", x.recall);
}
template <class V> void fields(V& v, ParamsEv& x) { v("agent", x.agent); v("run", x.run); v("params", x.params); v("build_id", x.build_id); }
template <class V> void fields(V& v, CycleEv& x)
{ v("in", x.in); v("scene", x.scene); v("points_repeat", x.points_repeat); v("insts", x.insts); v("out", x.out); }

struct ExistEv { rc::countable::existence::FrameRecord rec; };

}   // namespace rc::countable::trk
namespace rc::countable::existence
{
template <class V> void fields(V& v, LookIn& x)
{
    v("id", x.id); v("node", x.node); v("looked", x.looked); v("first", x.first); v("dt", x.dt); v("hit", x.hit); v("pd", x.pd);
    v("pf", x.pf); v("cell", x.cell); v("m_cell", x.m_cell); v("mean", x.mean); v("P", x.P); v("det_mean", x.det_mean);
    v("det_cov", x.det_cov); v("unoccluded", x.unoccluded); v("frame", x.frame);
}
template <class V> void fields(V& v, NodeRec& x)
{
    v("L_occ0", x.L_occ0); v("L_cls0", x.L_cls0); v("run0", x.run0); v("label_in_occupancy", x.label_in_occupancy);
    v("label_prior_L", x.label_prior_L); v("L_occ1", x.L_occ1); v("L_cls1", x.L_cls1); v("in_room", x.in_room); v("p_room", x.p_room);
    v("keep", x.keep);
}
template <class V> void fields(V& v, FrameRecord& x)
{
    v("stamp_ms", x.stamp_ms); v("hazard", x.hazard); v("gate_chi2", x.gate_chi2); v("R2", x.R2); v("poly", x.poly);
    v("looks", x.looks); v("nodes", x.nodes); v("removed", x.removed);
}
}   // namespace rc::countable::existence
namespace rc::countable::trk
{
template <class V> void fields(V& v, ExistEv& x) { v("rec", x.rec); }

using TapeEvent = std::variant<ParamsEv, CycleEv, ExistEv>;   // on disk: the variant index + 1; append new events at the END only

// ── Writer: one per agent run (the agent's tracker) ───────────────────────────────────────────────────────────────────────
class TapeWriter
{
public:
    static std::unique_ptr<TapeWriter> open(const std::string& path)
    {
        auto w = std::unique_ptr<TapeWriter>(new TapeWriter);
        w->f_.open(path, std::ios::binary | std::ios::trunc);
        w->f_.imbue(std::locale::classic());
        if (not w->f_) return nullptr;
        w->path_ = path;
        w->f_.write(kTapeMagic, sizeof kTapeMagic);
        w->f_.write(reinterpret_cast<const char*>(&kTapeVersion), sizeof kTapeVersion);
        w->f_.flush();
        if (not w->f_) return nullptr;
        return w;
    }
    void params(const ParamsEv& p) { write(1, rc::replay::encode(p)); }
    // The points of a slice whose packet was already written (same frame id) are not written again (points_repeat).
    void cycle(CycleEv ev)
    {
        if (dead_) return;
        ev.points_repeat = ev.in.pkt_valid and have_last_ and ev.in.frame_id == last_frame_;
        if (ev.points_repeat) for (auto& s : ev.in.slices) s.points.clear();
        if (ev.in.pkt_valid) { last_frame_ = ev.in.frame_id; have_last_ = true; }
        write(2, rc::replay::encode(ev));
    }
    void exist(const ExistEv& e) { write(3, rc::replay::encode(e)); }
    const std::string& path() const { return path_; }
    bool dead() const { return dead_; }
    std::uint64_t bytes() const { return bytes_; }

private:
    TapeWriter() = default;
    void write(std::uint32_t type, const std::string& payload)
    {
        if (dead_) return;
        const std::uint64_t len = payload.size();
        f_.write(reinterpret_cast<const char*>(&type), sizeof type);
        f_.write(reinterpret_cast<const char*>(&len), sizeof len);
        f_.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        f_.flush();   // a crashed agent leaves a tape that replays up to its last whole cycle
        if (not f_)
        {
            dead_ = true;
            std::printf("Model.ReplayDump: tracker tape %s write FAILED after %llu bytes; truncated there\n", path_.c_str(),
                        static_cast<unsigned long long>(bytes_));
            std::fflush(stdout);
            return;
        }
        bytes_ += sizeof type + sizeof len + len;
    }
    std::ofstream f_;
    std::string path_;
    std::int64_t last_frame_ = -1;
    bool have_last_ = false, dead_ = false;
    std::uint64_t bytes_ = 0;
};

// ── Reader ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
class TapeReader
{
public:
    bool open(const std::string& path)
    {
        f_.open(path, std::ios::binary | std::ios::ate);
        if (not f_) { err_ = "cannot open " + path; return false; }
        size_ = static_cast<std::uint64_t>(f_.tellg());
        f_.seekg(0);
        char magic[8]{};
        std::uint32_t ver = 0;
        f_.read(magic, sizeof magic);
        f_.read(reinterpret_cast<char*>(&ver), sizeof ver);
        if (not f_ or std::memcmp(magic, kTapeMagic, sizeof kTapeMagic) != 0) { err_ = path + " is not a tracker tape"; return false; }
        if (ver < 1 or ver > kTapeVersion) { err_ = path + " has tape version " + std::to_string(ver); return false; }
        version_ = ver;
        return true;
    }
    // The next whole event (a truncated last event ends the stream; error() says so). Unknown event types are skipped.
    bool next(TapeEvent& e)
    {
        for (;;)
        {
            std::uint32_t type = 0;
            std::uint64_t len = 0;
            if (not f_.read(reinterpret_cast<char*>(&type), sizeof type)) return false;
            if (not f_.read(reinterpret_cast<char*>(&len), sizeof len)) { err_ = "truncated event header"; return false; }
            const std::uint64_t at = static_cast<std::uint64_t>(f_.tellg());
            if (len > size_ - std::min(at, size_)) { err_ = "truncated last event"; return false; }
            buf_.resize(len);
            if (not f_.read(buf_.data(), static_cast<std::streamsize>(len))) { err_ = "truncated last event"; return false; }
            if (type == 1) { ParamsEv p; if (not rc::replay::decode(buf_, p, diag_)) { err_ = "malformed params"; return false; } e = std::move(p); return true; }
            if (type == 2)
            {
                CycleEv c;
                if (not rc::replay::decode(buf_, c, diag_)) { err_ = "malformed cycle"; return false; }
                if (c.points_repeat)
                    for (auto& s : c.in.slices)
                        for (const auto& p : last_slices_) if (p.index == s.index) { s.points = p.points; break; }
                if (c.in.pkt_valid) last_slices_ = c.in.slices;
                e = std::move(c);
                return true;
            }
            if (type == 3) { ExistEv x; if (not rc::replay::decode(buf_, x, diag_)) { err_ = "malformed existence event"; return false; } e = std::move(x); return true; }
            ++skipped_;
        }
    }
    const rc::replay::Diag& diag() const { return diag_; }
    const std::string& error() const { return err_; }
    int skipped_events() const { return skipped_; }
    std::uint32_t version() const { return version_; }

private:
    std::uint32_t version_ = 0;
    std::ifstream f_;
    std::string buf_, err_;
    rc::replay::Diag diag_;
    std::uint64_t size_ = 0;
    int skipped_ = 0;
    std::vector<SliceIn> last_slices_;
};

}   // namespace rc::countable::trk
