// countable_tracker_core.h — the instance lifecycle's decisions (birth / associate / merge) as code with no graph in it (TR1).
//
// ★WHY. The replay tap (countable_replay.h) starts at an instance's birth, so the stages before it — which masks become a
// candidate, which candidate is born, which detection feeds which instance, which duplicate is merged away — could be tested
// only live. Those stages are where the live failures were (missed and phantom births, 61 chair rebirths in P03, a bed never
// re-associated in P04). This header holds the part of SpecificWorker::run_instance_tracker that DECIDES, as functions of
// recorded inputs, so the agent and the offline replay (tools/replay/tracker_replay.cpp) run the same code:
//   · build_detections : one detection per admissible ZED slice of the class, with its per-frame birth evidence
//                        (fusion × plausibility × room envelope × foreign claims × self-body × mask quality);
//   · tracker_params   : rc::TrackerParams from the class config;
//   · merge_decide : the merge sweep's decision (RO5: one object vs two, rc::one_or_two in countable_merge_explain.h);
//   · bank_observation : the probation burst (common/birth_fragment) fed by the candidates the tracker reported;
//   · decide_births    : per promoted candidate, its burst, the room-containment verdict, the burst admission and the ltom
//                        resurrection choice.
// What still needs the graph is computed by the agent and handed in per slice as a number (SliceIn): the update-admissibility
// of the frame (ego motion), the self-body world fraction (body←zed), the room-envelope support (the fitter's wall model) and
// the residual mass under the detection (residual_concept's field). The tape (countable_tracker_tape.h) records those numbers;
// the replay does not recompute them.
// No new constants: every number below is the class config's (CoreParams), as it was in run_instance_tracker.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <print>
#include <string>
#include <vector>
#include <Eigen/Dense>

#include "countable_belief.h"                                   // CountableBelief::candidate_plausibility, CountableBeliefParams
#include "countable_support_stager.h"                           // OF1 Task 8: a rests_on candidate's base (candidate_base)
#include "countable_merge_explain.h"                            // rc::merge_keep_key (WF1)
#include "../../common/instance_tracker/instance_tracker.h"     // rc::InstanceTracker / TrackView / DetectionView
#include "../../common/instance_tracker/birth_evidence.h"       // rc::birth::evidence
#include "../../common/exclusion/claims.h"                      // rc::exclusion::Claim / p_unclaimed (the pure half)
#include "../../common/birth_fragment/birth_fragment.h"         // rc::BirthFragment / Burst
#include "../../common/room_resolve/room_containment.h"         // rc::room::birth_verdict
#include "../../common/recall_match/recall_match.h"             // rc::RecallCand / choose_recall
#include "../../common/capture_clock/capture_clock.h"           // rc::capture::LookAcf / SceneTime
#include "../../common/footprint/footprint.h"                   // rc::geom::Footprint / overlap_ratio

namespace rc::countable::trk
{

// Everything the decisions read from the class config (the agent fills it once from CountableConfig; the tape records it).
struct CoreParams
{
    std::string concept_class;
    // rc::TrackerParams
    float gate_mahalanobis = 9.0f, gate_fallback_m = 0.5f, detection_noise_m = 0.35f, birth_frames = 8.0f, birth_min_sep_m = 0.6f;
    rc::capture::LookAcf look_acf;
    // per-detection birth evidence
    bool  birth_fusion = false;
    float birth_fusion_gain = 0.0f, birth_fusion_mass_ref = 0.0f;
    bool  filter_enabled = true, filter_log = false, pmb = false, self_body = true;
    // SHAPE GATE (spec 2026-12-14 rev 1, bed fault c; common/instance_tracker/shape_gate.h): association scores the detection's points
    // against the believed solid (one-sided size/height excess + self-body), at the centre gate's tail probability. The agent sets it
    // on; a tape written before the field replays with it off (the decisions it recorded). shape_edge_var = the detector's boundary
    // error variance (kZedYoloBoundaryStdM², measured).
    bool  shape_gate = false;
    float shape_edge_var = 0.0f;
    // SHAPE ENVELOPE (spec 2026-12-25-shape-statistic-envelope-design.md §5): the believed solid the shape gate scores against is the
    // envelope of the belief's parts (shape_envelope(), common/instance_tracker/shape_gate.h) instead of the oriented box. The agent
    // sets it on; a tape written before the field replays with it off (the decisions it recorded); tracker_replay overrides it.
    bool  shape_envelope_bbox = false;
    // EXPLAIN BEFORE BIRTH (spec 2026-12-26 one-question-same-object §4.1): a detection every gate left unassigned is asked the merge's
    // own question (rc::one_or_two of the node against the detection as a seed belief); "one object" wins ⇒ it is the node's, not a birth.
    // Tracker.OneQuestion; a tape written before the field replays with it off (the decisions it recorded).
    bool  one_question = false;
    CountableBeliefParams plaus;                       // the birth gate's plausibility params (run_instance_tracker's plaus_p)
    float periph_ref = 0.5f, absence_range_ref_m = 2.5f, absence_range_power = 2.0f;   // rc::birth::Detectability
    float birth_width_m = 1.0f, birth_depth_m = 0.6f, band_z0 = 0.0f, band_z1 = 0.75f;  // the candidate box for the claims
    // birth admission
    bool  frag_enabled = true;
    float frag_cell_m = 0.03f;
    std::int32_t frag_max_pts = 20000;
    std::uint64_t frag_delta_ms = 4000;
    float admit_plausibility = 0.0f;
    float prior_footprint_m = 0.6f, prior_depth_m = -1.0f;
    float recall_pi_move = 0.05f, recall_log_prior_new = 0.0f;
    // merge
    float merge_overlap = 0.05f;          // RO5: only the switch (> 0 = the sweep runs); the value is not a threshold
    float merge_clutter_rate = 0.0f;      // RO5: the class's MEASURED residual false-mask rate λ_fa per frame (mask_pd_by_visibility.csv,
                                          // Jeffreys); ≤ 0 only on a tape written before the field (the agent refuses to start
                                          // without it): such a tape replays the merge with the beliefs alone (re-review N4)
    float merge_split_prob = 0.0f;        // RO5 round 2: P(a detected object yields TWO masks) — Tracker.MergeSplitProb (⚑ flagged)
    float merge_log_prior_two = 0.0f;     // RO5 round 2: log prior odds of "two objects" vs "one" — Tracker.MergeLogPriorTwo
};

// One mask slice of the class as the tracker sees it, plus the graph-dependent numbers the agent computed for it.
struct SliceIn
{
    std::int32_t index = -1;                 // its index in the mask packet (the assignment maps back to it)
    std::string  label;
    float confidence = 0.0f, range = 0.0f, depth_var = 0.0f;
    bool  support_ok = false;                // support_end > support_begin
    bool  may_fit = false;                   // MaskSlice::may_fit_geometry()
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    std::vector<Eigen::Vector3f> points;     // slice_cloud(pkt, index): the room-frame support points
    float frame_weight = -1.0f;              // CountableFitter::frame_weight ∈ [0,1] (BB2: the update rule's share of a still frame); < 0 ⇒ a v1/v2 tape
    bool  admissible = false;                // v1/v2 tapes only: the binary CountableFitter::frame_admissible they recorded
    float world_fraction = 1.0f;             // slice_world_fraction (body←zed); 1 when Tracker.BirthSelfBody is off
    float interior_support = 1.0f;           // CountableFitter::interior_support (the room envelope)
    float residual_mass = -1.0f;             // residual mass under it (birth fusion); < 0 ⇒ the field was not read
};

// One tracker cycle's inputs.
struct CycleIn
{
    std::int64_t  cycle = 0;
    bool          pkt_valid = false;
    std::int64_t  frame_id = -1;
    std::uint64_t stamp_ms = 0;
    bool          new_observation = false;
    std::uint64_t room_id = 0;
    bool          has_polygon = false;
    // RO1: ltom has stated its offers for the working room (recall_resolved.h), or there is no ltom. false ⇒ births HOLD (the WAIT):
    // the candidate keeps its evidence, no node is made, because a birth now could not tell "nothing remembered here" from "not
    // told yet". Default true: a tape written before the field existed ran with the statement in.
    bool          recall_known = true;
    std::vector<Eigen::Vector2f>     polygon;
    std::vector<rc::exclusion::Claim> claims;
    std::vector<SliceIn>             slices;   // the class's slices only (every other label is skipped first)
    // OF1 Task 8: a rests_on class's support candidates this cycle (CountableFitter::support_candidates: floor, unmodelled surface,
    // every `on` node) and A_room (m²). Empty for every other class and in every tape written before the field: the birth then
    // weighs the cloud on the class's single span, exactly as before.
    std::vector<rc::countable::support::Candidate> support_cands;
    double room_area_m2 = 0.0;
};

// OF1 Task 8: the unclaimed fraction of a RESTING candidate, as the expectation over its support responsibilities r_k: under "rests on
// k" its body band is [μ_k + band_z0, μ_k + band_z1] (the birth band above that surface), and k's own claim is not a competitor —
// the object is ON it by hypothesis, so the two volumes meet at k's top and share none. Σ_k r_k · p_unclaimed(claims \ {k}, band_k).
// `who` names the claim of the hypothesis that weighs most in the deficit (a log only).
inline float resting_unclaimed(const rc::geom::Footprint& cand, const CycleIn& in, const CoreParams& p,
                               const rc::countable::support::State& r, const rc::exclusion::Claim** who)
{
    namespace sup = rc::countable::support;
    float out = 0.0f, worst = 0.0f;
    std::vector<rc::exclusion::Claim> others;
    for (const auto& k : in.support_cands)
    {
        const auto it = std::ranges::find(r.r, sup::key_of(k), &std::pair<std::uint64_t, float>::first);
        if (it == r.r.end()) continue;
        others.clear();
        for (const auto& c : in.claims) if (not (k.kind == sup::Kind::node and c.id == k.id)) others.push_back(c);
        const rc::exclusion::Claim* w = nullptr;
        const float u = rc::exclusion::p_unclaimed(cand, others, &w, k.top_mean + p.band_z0, k.top_mean + p.band_z1);
        out += it->second * u;
        if (who and it->second * (1.0f - u) > worst)
        {
            worst = it->second * (1.0f - u);
            *who = w ? &*std::ranges::find(in.claims, w->id, &rc::exclusion::Claim::id) : nullptr;   // the caller's own copy
        }
    }
    return out;
}

// OF1 Task 8: a resting candidate at `xy`: its support responsibilities (prior-only readout, the tracker's detection noise as the
// position covariance) and their moment-matched base. Only called with a non-empty candidate set.
inline rc::countable::support::Base resting_base(rc::countable::support::State& r, const CycleIn& in, const CoreParams& p,
                                                 const Eigen::Vector2f& xy)
{
    namespace sup = rc::countable::support;
    const sup::ClassHeight ch{p.plaus.prior_height_m, p.plaus.prior_height_std * p.plaus.prior_height_std};   // the own height
    return sup::candidate_base(r, in.support_cands, ch, xy,
                               Eigen::Matrix2f::Identity() * (p.detection_noise_m * p.detection_noise_m), in.room_area_m2);
}

inline rc::TrackerParams tracker_params(const CoreParams& p, const rc::capture::SceneTime* scene)
{
    rc::TrackerParams tp;
    tp.gate_mahalanobis = p.gate_mahalanobis;
    tp.gate_fallback_m  = p.gate_fallback_m;
    tp.detection_noise_m = p.detection_noise_m;
    tp.birth_frames     = p.birth_frames;
    tp.death_frames     = std::numeric_limits<int>::max();   // never retire by occlusion (see countable_config.h)
    tp.birth_min_sep_m  = p.birth_min_sep_m;
    tp.multi_det_per_track = true;
    tp.nll_cost         = true;
    tp.look_acf = &p.look_acf;
    tp.scene    = scene;
    tp.shape_gate = p.shape_gate;
    tp.shape_edge_var = p.shape_edge_var;
    return tp;
}

// The detections of one cycle, in packet order (run_instance_tracker's loop; its comments explain each factor).
inline std::vector<rc::DetectionView> build_detections(const CycleIn& in, const CoreParams& p, bool quiet = false)
{
    std::vector<rc::DetectionView> dets;
    if (not in.pkt_valid) return dets;
    const rc::birth::Detectability detectability{p.periph_ref, p.absence_range_ref_m, p.absence_range_power};
    for (const auto& sl : in.slices)
    {
        const int i = sl.index;
        if (sl.label != p.concept_class or not sl.support_ok or not sl.may_fit) continue;
        if (sl.depth_var > 0.0f) continue;   // ricoh is bearing-only
        rc::DetectionView dv;
        dv.xy = {sl.centroid.x(), sl.centroid.y()};
        dv.slice_index = i;
        dv.birthable = true;
        if (p.shape_gate)
        {   // the shape gate reads the slice's points (alive in `in` through the tracker update) and its self-body share
            dv.pts = &sl.points;
            dv.world_fraction = p.self_body ? sl.world_fraction : 1.0f;
        }
        if (p.birth_fusion and sl.residual_mass >= 0.0f)
        {
            const float m = sl.residual_mass;
            const float s = m / (m + std::max(1e-3f, p.birth_fusion_mass_ref));
            dv.birth_evidence = 1.0f + p.birth_fusion_gain * s;
        }
        // OF1 Task 8: a RESTING class weighs its candidate against each surface it may rest on (the marginalised plausibility) and
        // its claims test is the expectation over the same responsibilities (below); with no support candidates (every other class)
        // both are exactly as before.
        rc::countable::support::State sup_r;
        if (not in.support_cands.empty()) resting_base(sup_r, in, p, dv.xy);
        if (p.filter_enabled)
        {
            const float cand_plaus = in.support_cands.empty()
                ? rc::CountableBelief::candidate_plausibility(sl.points, p.plaus)
                : rc::CountableBelief::candidate_plausibility(sl.points, p.plaus, in.support_cands, sup_r);
            if (not p.pmb) dv.birth_evidence *= cand_plaus;
            if (p.filter_log and not quiet)
                std::print("[{}-filter] birth cand slice={} plaus={:.3f} → birth_ev={:.3f}{}\n",
                           p.concept_class, i, cand_plaus, dv.birth_evidence, p.pmb ? " (pmb: not applied)" : "");
        }
        const float support = sl.interior_support;
        dv.birth_evidence *= support;
        if (not in.claims.empty())
        {
            const rc::geom::Footprint cand{dv.xy.x(), dv.xy.y(), p.birth_width_m, p.birth_depth_m, 0.0f};
            const rc::exclusion::Claim* who = nullptr;
            const float unclaimed = in.support_cands.empty()
                ? rc::exclusion::p_unclaimed(cand, in.claims, &who, p.band_z0, p.band_z1)
                : resting_unclaimed(cand, in, p, sup_r, &who);
            dv.birth_evidence *= unclaimed;
            if (unclaimed < 0.99f and not quiet)
                std::print("[{}-filter] birth cand slice={} CLAIMED by '{}' ({:.0f}%): birth_ev x{:.2f} -> {:.3f}\n",
                           p.concept_class, i, who ? who->node : "?", 100.0f * (1.0f - unclaimed), unclaimed, dv.birth_evidence);
        }
        if (support < 0.99f and p.filter_log and not quiet)
            std::print("[{}-filter] birth cand slice={} OUTSIDE/at layout edge: interior_support={:.3f} → birth_ev={:.3f}\n",
                       p.concept_class, i, support, dv.birth_evidence);
        if (p.self_body)
        {
            const float world = sl.world_fraction;
            dv.birth_evidence *= world;
            if (world < 0.99f and p.filter_log and not quiet)
                std::print("[{}-filter] birth cand slice={} ON THE ROBOT ({:.0f}% of points on the body): "
                           "birth_ev x{:.2f} -> {:.3f}\n",
                           p.concept_class, i, 100.0f * (1.0f - world), world, dv.birth_evidence);
        }
        const rc::birth::MaskQuality mq{sl.confidence, sl.range};
        // BB2: the frame's weight toward CREATING an object is the update rule's (continuous). A v1/v2 tape recorded the binary
        // predicate instead (frame_weight < 0): it replays as 1/0, exactly what that build decided.
        const float frame_w = sl.frame_weight >= 0.0f ? sl.frame_weight : (sl.admissible ? 1.0f : 0.0f);
        const float quality = rc::birth::evidence(mq, detectability, in.new_observation, frame_w);
        dv.birth_evidence *= quality;
        dv.wall_ms = in.new_observation ? in.stamp_ms : 0;
        if (p.filter_log and not quiet)
            std::print("[{}-filter] birth cand slice={} weight={:.3f} (conf={:.2f} range={:.1f}m frame_w={:.3f}){} → birth_ev={:.3f}\n",
                       p.concept_class, i, quality, sl.confidence, sl.range, frame_w,
                       in.new_observation ? "" : " STALE(0)", dv.birth_evidence);
        dets.push_back(dv);
    }
    return dets;
}

// The slice a detection came from (its recorded cloud); nullptr when the index is not in this cycle's slices.
inline const SliceIn* slice_of(const CycleIn& in, int slice_index)
{
    for (const auto& s : in.slices) if (s.index == slice_index) return &s;
    return nullptr;
}

// Bank this NEW observation's cloud against the candidate each detection fed, then free the expired candidates' bursts
// (run_instance_tracker's BIRTH FRAGMENT block).
inline void bank_observation(rc::BirthFragment& frag, const CycleIn& in, const std::vector<rc::DetectionView>& dets,
                             const rc::TrackerResult& res, const CoreParams& p)
{
    if (p.frag_enabled and in.pkt_valid and in.new_observation)
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
            if (res.cand_of_det[d] != 0)
            {
                const SliceIn* s = slice_of(in, dets[d].slice_index);
                static const std::vector<Eigen::Vector3f> none;
                frag.accumulate(res.cand_of_det[d], s ? s->points : none, in.stamp_ms, p.frag_cell_m,
                                static_cast<std::size_t>(std::max(1, p.frag_max_pts)));
            }
    frag.expire(res.expired_candidates);
}

// The association gate's position covariance of an initialised instance (SpecificWorker::track_xy_cov): the belief's (cx, cy)
// variances + the localisation chain's share (zero on the persistent path, spec 7c.7 b); diagonal, as it always was.
// B: CountableBelief, or the replay's view of a recorded covariance (covariance(), published_chain_var()).
template <class B> Eigen::Matrix2f track_cov(const B& b, float chain_xx, float chain_yy)
{
    Eigen::Matrix2f c = Eigen::Matrix2f::Zero();
    const auto& S = b.covariance();   // Σ over [cx,cy,H,w,h,yaw]
    const Eigen::Vector2f chain_var = b.published_chain_var(chain_xx, chain_yy);
    c(0, 0) = S(0, 0) + chain_var.x();
    c(1, 1) = S(1, 1) + chain_var.y();
    return c;
}

// The merge decision (RO5): are two instances ONE object or TWO? rc::one_or_two (countable_merge_explain.h) compares the hypotheses
// on both position beliefs (μ, P: the belief Σ, a cold-start σ included) and the latest look's detections; the merge is the MAP
// (P(one) > ½), and the payload is P(one). It replaced "footprint overlap ≥ Tracker.MergeOverlap", which merged two real chairs
// 0.92 m apart because a cold start's footprint was its cloud's extent (GR5 finding 3). Tracker.MergeOverlap is now only the
// switch (≤ 0 = no merge sweep). The exclusion disc is the class's: min(prior width, prior depth).
// The class's merge model: its typical footprint and its spread (the room a part has inside ONE object, the exclusion of TWO), the
// measured clutter κ = λ_fa / A (⚑ A_view = A), the split probability (⚑), the detection noise and Tracker.MergeLogPriorTwo.
inline rc::MergeModel merge_model(const CoreParams& p, float room_area_m2)
{
    rc::MergeModel m;
    m.R = p.detection_noise_m;
    m.area_m2 = room_area_m2;
    m.width_m = p.prior_footprint_m;
    m.depth_m = p.prior_depth_m > 0.0f ? p.prior_depth_m : p.prior_footprint_m;
    m.width_sd = p.plaus.prior_footprint_std;
    m.depth_sd = p.plaus.depth_std();
    m.kappa = (p.merge_clutter_rate > 0.0f and room_area_m2 > 0.0f) ? p.merge_clutter_rate / room_area_m2 : 0.0f;
    m.p_split = p.merge_split_prob;
    m.log_prior_two = p.merge_log_prior_two;
    return m;
}
inline std::optional<float> merge_decide(const rc::MergeTrack& a, const rc::MergeTrack& b, std::span<const Eigen::Vector2f> last_dets_xy,
                                         float room_area_m2, const CoreParams& p)
{
    const auto o = rc::one_or_two(a, b, last_dets_xy, merge_model(p, room_area_m2));
    return o.log_odds > 0.0 ? std::optional{static_cast<float>(o.p_one)} : std::nullopt;
}

// One promoted candidate, as the birth loop decides it.
enum class BirthFate : std::int32_t { born = 0, suppressed = 1, deferred = 2, refused = 3 };
struct BirthReq { int det = -1; Eigen::Vector3f c = Eigen::Vector3f::Zero(); bool pmb = false; std::uint64_t cand_id = 0; };
struct BirthDecision
{
    BirthReq req;
    BirthFate fate = BirthFate::born;
    bool  burst_span_dropped = false;       // the burst was too long to be one view (the birth stands, the cloud is dropped)
    std::int64_t burst_span_ms = 0;
    std::optional<rc::Burst> burst;
    float burst_plaus = -1.0f;              // the admission's plausibility (< 0: not evaluated)
    std::optional<rc::Resurrect> resurrect;
    float resurrect_p = 0.0f;
    bool  recall_area_defaulted = false;    // recall was weighed with no room area (no outline): the default area (a log)
};

// The birth loop's decisions, in order (run_instance_tracker's BIRTH block without its side effects: the agent creates the
// nodes, logs and counts). `recall` is consumed take-once, as there; `polygon` is the fitter's room outline.
// OF1 Task 8: `in` carries a rests_on class's support candidates (empty otherwise): the burst's admission is then marginalised over
// them at the burst's centre, as the per-frame weighting is.
inline std::vector<BirthDecision> decide_births(rc::BirthFragment& frag, const std::vector<BirthReq>& reqs,
                                                const std::vector<Eigen::Vector2f>& polygon, bool has_polygon,
                                                std::vector<rc::RecallCand>& recall, const CoreParams& p, const CycleIn* in = nullptr)
{
    std::vector<BirthDecision> out;
    out.reserve(reqs.size());
    for (const auto& b : reqs)
    {
        BirthDecision dcs;
        dcs.req = b;
        const Eigen::Vector3f& c = b.c;
        if (not b.pmb and p.frag_enabled and b.cand_id != 0)
        {
            dcs.burst = frag.take(b.cand_id);
            if (dcs.burst and not rc::BirthFragment::span_ok(*dcs.burst, p.frag_delta_ms))
            {
                dcs.burst_span_dropped = true;
                dcs.burst_span_ms = static_cast<std::int64_t>(dcs.burst->span_ms());
                dcs.burst.reset();
            }
        }
        const auto verdict = rc::room::birth_verdict(polygon, Eigen::Vector2f(c.x(), c.y()),
                                                     0.5f * std::max(p.prior_footprint_m, p.prior_depth_m));
        if (verdict != rc::room::BirthVerdict::Admit)
        {
            dcs.fate = verdict == rc::room::BirthVerdict::Suppress ? BirthFate::suppressed : BirthFate::deferred;
            out.push_back(std::move(dcs));
            continue;
        }
        if (dcs.burst and p.filter_enabled and p.admit_plausibility > 0.0f)
        {
            if (in != nullptr and not in->support_cands.empty())
            {
                rc::countable::support::State r;
                resting_base(r, *in, p, Eigen::Vector2f(c.x(), c.y()));
                dcs.burst_plaus = rc::CountableBelief::candidate_plausibility(dcs.burst->pts, p.plaus, in->support_cands, r);
            }
            else
                dcs.burst_plaus = rc::CountableBelief::candidate_plausibility(dcs.burst->pts, p.plaus);
            if (dcs.burst_plaus < p.admit_plausibility)
            {
                dcs.fate = BirthFate::refused;
                out.push_back(std::move(dcs));
                continue;
            }
        }
        if (not recall.empty())
        {
            const float area = has_polygon ? rc::polygon_area(polygon) : 0.f;
            rc::recall::Params rp{p.recall_pi_move, p.recall_log_prior_new};
            if (area > 0.f) rp.room_area_m2 = area;
            else dcs.recall_area_defaulted = true;
            if (const auto pick = rc::choose_recall(Eigen::Vector2f(c.x(), c.y()), p.detection_noise_m, recall, rp))
            {
                dcs.resurrect = pick->who;
                dcs.resurrect_p = pick->p;
            }
        }
        out.push_back(std::move(dcs));
    }
    return out;
}

}   // namespace rc::countable::trk
