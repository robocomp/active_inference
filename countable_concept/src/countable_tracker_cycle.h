// countable_tracker_cycle.h — ONE tracker cycle, orchestrated with no graph in it (TR1 fix round 1, review I1).
//
// run_cycle() is the body of SpecificWorker::run_instance_tracker: snapshot the instances → merge sweep → tracks → detections →
// InstanceTracker → bank the bursts → birth requests → recall → decide_births → the nodes; it returns the cycle's tape record
// (CycleEv) filled as it goes. The agent, the replay (countable_tracker_replay.h) and the test (tracker_replay_test.cpp) all call
// it; what differs between them is only what the HOOKS do:
//   h.snapshot()                → std::vector<InstIn>     the instances before the merge, in the caller's map order
//   h.merge(last_dets_xy, area) → vector<pair<keep,drop>> the merge sweep (merge_sweep below) and its retirements
//   h.tracks()                  → std::vector<TrackView>  the instances after the merge (track_view below)
//   h.on_hold(bool)             →                         a WAIT episode began / ended (a log)
//   h.on_tracked(in, dets, res, tracks)                   logs, counters, and routing each assigned slice to its instance
//   h.pmb_births(in, dets, res, tracks) → vector<BirthReq> the PMB arm's promotions (pmb only; the replay refuses pmb)
//   h.denied(det, look, merge model) → bool               OPTIONAL: a person denied the object at that place (is_denied): no birth
//   h.recall()                  → vector<RecallCand>      the ltom recall candidates (asked only when a birth is requested)
//   h.birth(decision, k, dets)  → uint64 node id          the side effects of one decided birth (0 = no node)
//   h.predict_detection(slice, track) → optional<PredictedDetection>   OPTIONAL (step 3d): where the track puts that slice's
//                                                          detection (the visible part's centroid); a Hooks without it gates on
//                                                          the centre (the replay: it has no camera)
// The per-instance helpers (inst_in, track_view, merge_sweep) are templates over the AGENT's instance fields (node_name, replay,
// ai2_initialized, matched_frames, model.state(), ai2_belief, chain_cov_xx/yy), so the test instantiates them on a type with the
// same members and the agent's snapshot / track / merge code is exercised off-line.
#pragma once

#include <algorithm>
#include <concepts>
#include <functional>
#include <limits>
#include <span>
#include <optional>
#include <utility>
#include <vector>

#include "countable_tracker_tape.h"
#include "../../common/track/merge_sweep.h"

namespace rc::countable::trk
{

// The lifecycle state that persists across cycles.
struct CycleState
{
    rc::InstanceTracker tracker;
    rc::BirthFragment frag;
    std::vector<Eigen::Vector2f> last_dets_xy;   // the previous cycle's detection centroids (the merge's keep key reads them)
};

template <class Inst> InstIn inst_in(std::uint64_t id, const Inst& inst)
{
    const auto& s = inst.model.state();
    InstIn r;
    r.id = id;
    r.node = inst.node_name;
    r.dump = inst.replay ? inst.replay->path() : std::string{};
    r.dump_events = inst.replay ? inst.replay->events() : 0;
    r.initialized = inst.ai2_initialized;
    r.matched_frames = inst.matched_frames;
    r.fp = {s.cx, s.cy, s.w, s.h, s.yaw};
    r.chain_xx = inst.chain_cov_xx;
    r.chain_yy = inst.chain_cov_yy;
    r.cov = inst.ai2_initialized ? track_cov(inst.ai2_belief, inst.chain_cov_xx, inst.chain_cov_yy) : Eigen::Matrix2f::Zero();
    return r;
}

// Tracks ← live instances: centre from the fit, XY cov from the belief's position covariance Σ (+ the localisation chain) so
// association uses the Mahalanobis innovation S = P + R²I, not the Euclidean fallback (matters for multi-instance).
// The believed solid the shape gate tests a detection against (common/instance_tracker/shape_gate.h): the belief's parts (the
// solid the beam and the offer use) and the variances of its boundaries — a footprint edge = the centre's (the gate covariance's
// mean axis variance, chain share included) + a half extent's ((σ_w² + σ_h²)/8: the mean of the two half-extent variances); the top
// = H's; the bottom = H's for a hanging body, 0 for a floor-anchored one (the floor is known).
// `envelope` picks the solid: the belief's whole box (+ panel) instead of its parts; the variances are the same.
template <class Belief> rc::assoc::ShapeEnvelope shape_envelope(const Belief& b, const Eigen::Matrix2f& cov, bool envelope)
{
    rc::assoc::ShapeEnvelope env;
    for (const auto& p : (envelope ? b.envelope_parts() : b.solid_parts()))
        env.parts.push_back({Eigen::Vector2f(float(p.c.x()), float(p.c.y())), float(p.yaw), float(p.half.x()), float(p.half.y()),
                             float(p.c.z() - p.half.z()), float(p.c.z() + p.half.z())});
    const auto& S = b.covariance();
    env.var_side = 0.5f * cov.trace() + (std::max(0.0f, S(3, 3)) + std::max(0.0f, S(4, 4))) / 8.0f;
    env.var_top  = std::max(0.0f, S(2, 2));
    const auto span = b.params().span();
    env.var_bot  = span.hangs() ? env.var_top + span.extent_var : 0.0f;   // the underside H − e: e learned (12-28) or a constant (0)
    return env;
}

template <class Inst> rc::TrackView track_view(std::uint64_t id, const Inst& inst, bool shape_envelope_bbox)
{
    rc::TrackView t;
    t.id = id;
    const auto& s = inst.model.state();
    t.xy = {s.cx, s.cy};
    if (inst.ai2_initialized)
    {
        t.cov = track_cov(inst.ai2_belief, inst.chain_cov_xx, inst.chain_cov_yy);
        t.has_cov = true;
        // the shape gate's believed solid (read only when it is on). The tracker replay's BeliefView carries no solid, so this
        // leaves it unset there; the replay's Hooks::tracks() sets it from the REPLAYED belief (countable_tracker_replay.h), and
        // only an instance with no usable dump gates on its centre alone (counted: ReplayReport::shape_centre_only)
        if constexpr (requires { inst.ai2_belief.solid_parts(); inst.ai2_belief.envelope_parts(); inst.ai2_belief.params(); })
            t.shape = shape_envelope(inst.ai2_belief, t.cov, shape_envelope_bbox);
    }
    return t;
}

// An instance as the merge sees it: the belief's (cx, cy) covariance WITHOUT the localisation chain's share (a pose error both tracks
// share cancels in their difference; the share is 0 on the persistent path anyway), and its yaw belief (mean, variance). One not yet
// fitted knows its place only from its birth detection, i.e. to the detection noise R, and nothing of its yaw.
template <class Inst> rc::MergeTrack merge_track(const Inst& in, const CoreParams& p)
{
    rc::MergeTrack t;
    const auto& s = in.model.state();
    t.mu = {s.cx, s.cy};
    t.yaw = s.yaw;
    t.w = s.w;
    t.h = s.h;
    if (in.ai2_initialized)
    {
        const auto& S = in.ai2_belief.covariance();   // Σ over [cx, cy, H, w, h, yaw]
        t.P = Eigen::Matrix2f::Zero();
        t.P(0, 0) = S(0, 0);
        t.P(1, 1) = S(1, 1);
        t.w_var = S(3, 3);
        t.h_var = S(4, 4);
        t.yaw_var = S(5, 5);
    }
    else
    {   // a seed: its size is the class's as far as anything is known (the prior's spread), its yaw unknown
        t.P = Eigen::Matrix2f::Identity() * (p.detection_noise_m * p.detection_noise_m);
        t.w_var = p.plaus.prior_footprint_std * p.plaus.prior_footprint_std;
        t.h_var = p.plaus.depth_std() * p.plaus.depth_std();
        t.yaw_var = std::numeric_limits<float>::infinity();
    }
    return t;
}

// A detection as the merge sees it, the belief it would seed: the uninitialised branch of merge_track (P = its own variance, else R²,
// isotropic; the class's size and spread; yaw unknown). One definition, for the explain-before-birth hook and the replay's gate CSV.
inline rc::MergeTrack seed_merge_track(const rc::DetectionView& d, const rc::MergeModel& mm, const CoreParams& p)
{
    rc::MergeTrack s;
    s.mu = d.xy;
    s.P = Eigen::Matrix2f::Identity() * (d.xy_var >= 0.0f ? d.xy_var : p.detection_noise_m * p.detection_noise_m);
    s.w = mm.width_m;
    s.h = mm.depth_m;
    s.w_var = p.plaus.prior_footprint_std * p.plaus.prior_footprint_std;
    s.h_var = p.plaus.depth_std() * p.plaus.depth_std();
    s.yaw_var = std::numeric_limits<float>::infinity();
    return s;
}

// P(the node and the detection are ONE object): the merge's own comparison, the detection as a seed belief, `look` = the cycle's
// OTHER detections (the seed already carries this one).
inline double p_one_seed(const rc::MergeTrack& node, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look,
                         const rc::MergeModel& mm, const CoreParams& p)
{
    return rc::one_or_two(node, seed_merge_track(d, mm, p), look, mm).p_one;
}

// "It is not a <class>", "there is nothing there": the object goes, and its place remembers the answer, or the next mask of the same thing
// would give birth to it again (ask-when-unsure, 2026-12-27). A detection is the denied thing when ONE object is more probable than two.
// The room is its NAME: its node is a new one each time the robot comes back.
struct Denial { std::string room; rc::MergeTrack where; };
inline bool is_denied(std::span<const Denial> denials, std::string_view room, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look,
                      const rc::MergeModel& mm, const CoreParams& p)
{ return std::ranges::any_of(denials, [&](const Denial& n) { return n.room == room and p_one_seed(n.where, d, look, mm, p) > 0.5; }); }

// The merge sweep (common/track): two instances are merged when ONE object is more probable than TWO (merge_decide, RO5); WF1: keep
// the one the latest look is more probable under (countable_merge_explain.h), matched frames only break a tie. retire(keep, drop,
// P(one)) does what retiring means to the caller (it must remove `drop` from `insts`). Returns the (keep, drop) pairs in order.
template <class Insts, class Retire>
std::vector<std::pair<std::uint64_t, std::uint64_t>> merge_sweep(Insts& insts, const std::vector<Eigen::Vector2f>& last_dets_xy,
                                                                  float room_area_m2, const CoreParams& p, Retire&& retire)
{
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    if (p.merge_overlap <= 0.0f) return out;
    rc::track::merge_overlapping_sweep(insts,
        [&](const auto& a, const auto& b) -> std::optional<float>
        {
            return merge_decide(merge_track(a, p), merge_track(b, p), last_dets_xy, room_area_m2, p);
        },
        [&](const auto& in)
        {
            const Eigen::Matrix2f P = in.ai2_initialized ? track_cov(in.ai2_belief, in.chain_cov_xx, in.chain_cov_yy)
                                                         : Eigen::Matrix2f::Zero();
            return rc::merge_keep_key({in.model.state().cx, in.model.state().cy}, P, last_dets_xy, p.detection_noise_m,
                                      in.matched_frames, in.ai2_initialized ? in.ai2_belief.absorbed_updates() : 0);
        },
        [&](std::uint64_t keep, std::uint64_t drop, auto&, const auto&, float ratio)
        {
            out.emplace_back(keep, drop);
            retire(keep, drop, ratio);
        });
    return out;
}

// The room area the merge weighs "two objects" with (each uniform over the room): the outline's, else recall's default (the same
// fallback decide_births uses for the recall prior).
inline float merge_room_area(const CycleIn& in)
{
    const float a = in.has_polygon ? rc::polygon_area(in.polygon) : 0.f;
    return a > 0.f ? a : rc::recall::Params{}.room_area_m2;
}

// One tracker cycle (see the header). `scene` is the scene-time mapping the looks are weighed with; it is snapshotted into the
// record at the tracker update (review M8).
template <class Hooks>
CycleEv run_cycle(CycleState& st, CycleIn in, const CoreParams& p, const rc::capture::SceneTime& scene, Hooks& h, bool quiet = false)
{
    CycleEv ev;
    ev.insts = h.snapshot();
    for (const auto& [k, d] : h.merge(st.last_dets_xy, merge_room_area(in))) { ev.out.merge_keep.push_back(k); ev.out.merge_drop.push_back(d); }
    const std::vector<rc::TrackView> tracks = h.tracks();
    rc::TrackerParams tp = tracker_params(p, &scene);
    st.tracker.set_params(tp);
    std::vector<rc::DetectionView> dets = build_detections(in, p, quiet);
    if constexpr (requires(const rc::TrackView& t) { { h.predict_detection(0, t) } -> std::same_as<std::optional<rc::PredictedDetection>>; })
        for (auto& d : dets)
            d.predict = [&h, si = d.slice_index](const rc::TrackView& t) { return h.predict_detection(si, t); };
    st.last_dets_xy.clear();
    for (const auto& d : dets) st.last_dets_xy.push_back(d.xy);
    // WAIT: no usable outline for the working room, or ltom has not yet said what it offers there (RO1) ⇒ hold births
    // (candidates keep their evidence; InstanceTracker). Not knowing the recall state is not "nothing remembered".
    const bool hold = not in.has_polygon or not in.recall_known;
    h.on_hold(hold);
    // EXPLAIN BEFORE BIRTH (spec 2026-12-26 one-question §4.1): the tracker asks, per unassigned detection and track, the hook's
    // P(one object); the merge's own model answers. The closure holds the Hooks by reference, so it lives for the update only.
    bool asking = false;
    if constexpr (requires(const rc::TrackView& t, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm)
                  { { h.p_one(t, d, look, mm) } -> std::convertible_to<double>; })
        if (p.one_question)
        {
            const rc::MergeModel mm = merge_model(p, merge_room_area(in));
            tp.one_object = [&h, mm](int d, const rc::TrackView& t, std::span<const rc::DetectionView> all) -> double
            {
                std::vector<Eigen::Vector2f> look;
                look.reserve(all.size());
                for (std::size_t o = 0; o < all.size(); ++o) if (o != std::size_t(d)) look.push_back(all[o].xy);
                return h.p_one(t, all[std::size_t(d)], look, mm);
            };
            st.tracker.set_params(tp);
            asking = true;
        }
    const rc::TrackerResult res = st.tracker.update(tracks, dets, p.pmb or hold);   // pmb: the tracker only associates
    if (asking)
    {   // the closure must not outlive the cycle
        tp.one_object = nullptr;
        st.tracker.set_params(tp);
    }
    ev.scene = SceneSnap::of(scene);
    // BIRTH FRAGMENT: bank this observation's cloud against the candidate it fed — BEFORE the births, so a candidate promoted
    // this cycle has the promoting frame in its burst too; only new observations; expiry unconditional.
    bank_observation(st.frag, in, dets, res, p);
    h.on_tracked(in, dets, res, tracks);

    std::vector<BirthReq> reqs;
    if (p.pmb)
    {
        if (not hold) reqs = h.pmb_births(in, dets, res, tracks);
    }
    else
        for (std::size_t k = 0; k < res.births.size(); ++k)
        {
            const SliceIn* s = slice_of(in, dets[res.births[k]].slice_index);
            reqs.push_back({res.births[k], s ? s->centroid : Eigen::Vector3f::Zero(), false,
                            k < res.birth_cand_ids.size() ? res.birth_cand_ids[k] : 0});
        }
    if constexpr (requires(const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm)
                  { { h.denied(d, look, mm) } -> std::convertible_to<bool>; })
        if (not reqs.empty())
        {
            const rc::MergeModel mm = merge_model(p, merge_room_area(in));
            std::erase_if(reqs, [&](const BirthReq& r)
            {
                std::vector<Eigen::Vector2f> look;
                for (std::size_t o = 0; o < dets.size(); ++o) if (o != std::size_t(r.det)) look.push_back(dets[o].xy);
                return h.denied(dets[std::size_t(r.det)], look, mm);
            });
        }
    std::vector<rc::RecallCand> recall;
    if (not reqs.empty()) recall = h.recall();
    for (const auto& r : recall) ev.out.recall.push_back(RecallRec::of(r));
    const auto decisions = decide_births(st.frag, reqs, in.polygon, in.has_polygon, recall, p, &in);
    for (std::size_t k = 0; k < decisions.size(); ++k)
    {
        BirthRec rec = BirthRec::of(decisions[k]);
        rec.new_id = h.birth(decisions[k], k, dets);
        ev.out.births.push_back(rec);
    }
    for (const auto& t : tracks) ev.out.track_ids.push_back(t.id);
    ev.out.assignment.assign(res.assignment.begin(), res.assignment.end());
    ev.out.cand_of_det = res.cand_of_det;
    ev.out.hold = hold;
    ev.in = std::move(in);
    return ev;
}

}   // namespace rc::countable::trk
