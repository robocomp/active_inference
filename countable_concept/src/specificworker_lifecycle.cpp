/*
 * specificworker_lifecycle.cpp — SpecificWorker's instance-lifecycle + ricoh-attention methods.
 *
 * Split from specificworker.cpp (same class, separate translation unit) to keep the orchestrator lean. Owns:
 *  - merge_overlapping_instances : physical-exclusion collapse of two instances fitted to one bed,
 *  - run_instance_tracker        : the ONLY birth/associate/merge path (shared rc::InstanceTracker),
 *  - process_ricoh_bearings      : ricoh-360 bearing-only PERIPHERAL ATTENTION (never births/fits).
 */

#include <limits>
#include "specificworker.h"

#include "../../common/peripheral_channel/peripheral_channel.h"   // THE shared ricoh path
#include "../../common/detect_probe/detect_probe.h"   // rc::probe — the detector's truth table (SHARED)

#include "../../common/existence_belief/existence_belief.h"   // rc::exist — peripheral CONFIRM-ONLY
#include "countable_geometry.h"   // rc::geom::footprint_overlap_ratio
#include "../../common/track/merge_instances.h"   // rc::track::merge_overlapping — the SHARED merge sweep
#include "countable_merge_explain.h"   // WF1: keep the instance the latest look is more probable under
#include "countable_pmb.h"   // PMB1: undetected intensity + candidate Bernoullis
#include "../../common/instance_tracker/birth_evidence.h"   // rc::birth — the SHARED CREATE policy
#include "../../common/exclusion/exclusion.h"               // rc::exclusion — the SHARED no-two-objects rule
#include "../../common/robot_footprint/robot_footprint.h"   // rc::RobotFootprint — the robot's own silhouette
#include "../../common/self_body/self_body.h"                                // rc::self_body — a point on the robot is not a bed

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <print>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "../../common/recall_match/recall_candidates.h"   // ltom recall: resurrect a remembered bed at birth
#include <set>
namespace
{   // THE one place a CountableBeliefParams gets its class-existence prior from the config (was three hand-copied blocks)
void set_class_prior(rc::CountableBeliefParams& p, const rc::CountableConfig& cfg)
{
    p.class_p_label_true = cfg.class_p_label_true;
    p.class_fit_H_m = cfg.class_fit_H_m; p.class_fit_w_m = cfg.class_fit_w_m; p.class_fit_h_m = cfg.class_fit_h_m;
    p.class_alt_std_m = cfg.class_alt_std_m;
    p.birth_height_noise_m = cfg.birth_height_noise_m;
    p.birth_height_outlier_frac = cfg.birth_height_outlier_frac;
    p.prior_depth_std   = cfg.ai2_prior_depth_std;     // the depth's own std, if the class declares one
    p.vertical_extent_m = cfg.vertical_extent_m;       // where the box stands (the birth height evidence reads it)
}
}
#include "../../common/room_resolve/room_resolve.h"   // rc::room::current_room_frame — the room is room_1/room_2/…, never the literal "room"
#include "../../common/room_resolve/room_containment.h"   // rc::room::birth_verdict

// ─── Instance lifecycle: merge / tracker / birth ─────────────────────────────────────────────────

// One mask slice's room-frame support points. Used both to score a birth candidate per-frame and to bank it
// into the candidate's burst, so the two always see exactly the same cloud. Bounds-checked: a truncated
// packet must not index past support_points.
std::vector<Eigen::Vector3f> SpecificWorker::slice_cloud(const rc::MaskIngestor::MasksPacket& pkt, int slice_index)
{
    if (slice_index < 0 or slice_index >= static_cast<int>(pkt.slices.size()))
        return {};
    const auto& sl = pkt.slices[slice_index];
    const std::size_t b = std::min<std::size_t>(sl.support_begin, pkt.support_points.size());
    const std::size_t e = std::min<std::size_t>(sl.support_end,   pkt.support_points.size());
    if (e <= b)
        return {};
    return {pkt.support_points.begin() + static_cast<std::ptrdiff_t>(b),
            pkt.support_points.begin() + static_cast<std::ptrdiff_t>(e)};
}

// SELF-BODY: how much of this ZED slice is evidence of the WORLD rather than of the robot's own body. See
// common/self_body/self_body.h for the model and the live case (countable_5 born on the robot's own top plate). The RAW
// camera-frame cloud is carried to the robot base by the STATIC body←zed mount (ts=0, rigid; the same
// transform CountableFitter::compute_object_observation uses), so the robot's pose — and its error — never enters.
// Fallback when the producer did not dual-publish camera points: the room-frame cloud through body←room (ts=0;
// birth only accrues on admissible, i.e. still-or-centred, frames, so the capture/now offset is small). σ is
// the per-point on-surface noise the fit itself uses (AI2SigmaBaseM) — no new constant.
// ★SHADOW's silhouette (rc::RobotFootprint::shadow(), the compiled hull incl. wheels). Another robot needs its
// own polygon here — language_agent/src/body_model.h has the mesh-from-graph loader.
float SpecificWorker::slice_world_fraction(const rc::MaskIngestor::MasksPacket& pkt, int slice_index)
{
    if (not inner_eigen_ or slice_index < 0 or slice_index >= static_cast<int>(pkt.slices.size()))
        return 1.0f;
    static const rc::RobotFootprint body = rc::RobotFootprint::shadow();
    const auto& sl = pkt.slices[slice_index];

    std::vector<Eigen::Vector3f> pts_robot;
    const auto carry = [&](const std::vector<Eigen::Vector3f>& src, const auto& T)
    {
        const std::size_t b = std::min<std::size_t>(sl.support_begin, src.size());
        const std::size_t e = std::min<std::size_t>(sl.support_end,   src.size());
        if (e <= b) return;
        pts_robot.reserve(e - b);
        for (std::size_t k = b; k < e; ++k)
            pts_robot.push_back((T * src[k].template cast<double>()).template cast<float>());
    };
    if (not pkt.support_points_cam.empty())
    {
        if (const auto m = rc::cached_rt(inner_eigen_, "body", "zed", 0); m.has_value())
            carry(pkt.support_points_cam, m.value());
    }
    else if (const auto m = rc::cached_rt(inner_eigen_, "body", rc::room::current_room_frame(*G), 0);
             m.has_value())
        carry(pkt.support_points, m.value());
    if (pts_robot.empty())
        return 1.0f;
    return rc::self_body::world_fraction(body.polygon(), pts_robot, cfg_.ai2_sigma_base_m);
}

// Retire one instance: drop its affordance node, forget it in the fitter, delete its graph node. The single
// teardown path shared by every lifecycle exit (merge / death), keeping the affordance+fitter+graph invariant.
void SpecificWorker::retire_instance(std::uint64_t id)
{
    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
        teardown_consumers(it->second);
    fitter_->forget_node(id);
    G->delete_node(id);
}


// The tracker's position covariance of an instance: the belief's (cx, cy) block's diagonal + the localisation chain's share (flag
// on: + 0, Σ already integrates e, spec 7c.7 b). ONE definition for the association gate and the merge's explanation key (WF1).
// An instance not yet initialised has no belief covariance: zero (the detection noise R alone).
Eigen::Matrix2f SpecificWorker::track_xy_cov(const rc::CountableInstance& inst) const
{
    Eigen::Matrix2f c = Eigen::Matrix2f::Zero();
    if (not inst.ai2_initialized) return c;
    const auto& S = inst.ai2_belief.covariance();   // Σ over [cx,cy,H,w,h,yaw]
    const Eigen::Vector2f chain_var = inst.ai2_belief.published_chain_var(inst.chain_cov_xx, inst.chain_cov_yy);
    c(0, 0) = S(0, 0) + chain_var.x();
    c(1, 1) = S(1, 1) + chain_var.y();
    return c;
}

// Data-driven multi-instance lifecycle (mirrors bottle_concept::run_instance_tracker). Beds are large
// static furniture, so birth_min_sep is wide, death is off, and overlaps merge. The only path that
// creates/associates bed instances (the prior-scaffold + greedy nearest-mask were removed in Stage 2).
// Collapse instances whose footprints overlap (same physical bed fitted twice): keep the one with more
// integrated fresh evidence, retire the other (affordance + node). Runs before tracking so a duplicate is
// gone before it is fed a mask. v1 keeps-best; precision-weighted DOF pooling is a later refinement.
void SpecificWorker::merge_overlapping_instances()
{
    if (cfg_.tracker_merge_overlap <= 0.0f)
        return;

    // The sweep is SHARED (common/track); only the two per-object questions stay here — when are two
    // fitted rectangles the same bed, and what does retiring one mean. The counter is filled by the
    // sweep itself, because three agents proved a call-site counter gets forgotten.
    rc::track::merge_overlapping(
        fitter_->instances(), ev_g_,
        [&](const auto& a, const auto& b) -> std::optional<float>
        {
            const float ratio = rc::geom::footprint_overlap_ratio(a.model.state(), b.model.state());
            return ratio >= cfg_.tracker_merge_overlap ? std::optional{ratio} : std::nullopt;
        },
        // WF1: keep the instance the latest look is more probable under (countable_merge_explain.h); matched frames only break a tie
        [&](const auto& in) { return rc::merge_keep_key({in.model.state().cx, in.model.state().cy}, track_xy_cov(in),
                                                         last_countable_dets_xy_, cfg_.tracker_detection_noise_m, in.matched_frames); },
        [&](std::uint64_t keep, std::uint64_t drop, auto&, const auto&, float ratio)
        {
            std::print("{}: [tracker] MERGE id={} into id={} (footprint overlap {:.2f})\n", cfg_.agent_name,
                       drop, keep, ratio);
            retire_instance(drop);
        });
}

// One tracker cycle: merge overlaps, build tracks from live instances (Mahalanobis gate on belief Σ) and
// detections from this frame's ZED "bed" slices, then apply the result (death / associate / birth). Ricoh
// slices are excluded here (bearing-only). This is the ONLY path that creates/associates bed instances.
void SpecificWorker::run_instance_tracker()
{
    merge_overlapping_instances();   // enforce physical exclusion before associating/birthing this cycle
    birth_slices_.clear();           // BM1: a birth slice indexes THIS cycle's packet only

    rc::TrackerParams tp;
    tp.gate_mahalanobis = cfg_.tracker_gate_mahalanobis;
    tp.gate_fallback_m  = cfg_.tracker_gate_fallback_m;
    tp.detection_noise_m = cfg_.tracker_detection_noise_m;
    // ET1: BirthFrames in NOMINAL looks: at unit quality, u ≥ 8 ⇔ N_eff ≥ N_eff*(8) = cfg_.neff_of(8) under this class's ACF (logged at
    // startup); the quality weights keep it reachable only in this form (fix round 3; the ET1 report)
    tp.birth_frames     = cfg_.tracker_birth_frames;
    // ET1 review M3: not a timeout of this agent — tracks are never retired by the tracker (removal is the existence belief's), and
    // a pending candidate expires on the first tracker cycle whose packet holds no matching detection: an event, not a count.
    // Birth A/B (Tracker.BirthModel): base = the tracker's streak to BirthFrames (above); pmb = countable_pmb.h, the tracker only associates.
    tp.death_frames     = std::numeric_limits<int>::max();   // never retire by occlusion (see countable_config.h)
    tp.birth_min_sep_m  = cfg_.tracker_birth_min_sep_m;
    tp.multi_det_per_track = true;   // fuse multiple ZED slices of one bed (one belief update per slice)
    // WF1 round 1 (review I3): the assignment cost is the detection's negative log-likelihood under each instance, ½(m² + ln|S|) — the
    // association's own model — not the raw m², under which a wide instance (a capped update's honest P̄ + ΔΔᵀ) out-bids a settled
    // neighbour for the neighbour's detections because it is wide (wall_attachment_test (f)). The gate stays m² ≤ 9.
    // ⚠ (re-review M6) the tracker's documented mixed scale: a track not yet ai2_initialized has no covariance and is costed by the
    // metric fallback r² ≥ 0, while a cov-bearing track's NLL can be negative, so on a contested detection every initialised track
    // outranks an uninitialised one. An instance is uninitialised only until its first fit (one cycle), so this is transient.
    tp.nll_cost         = true;
    tp.look_acf = &cfg_.look_acf;     // ET1: births on N_eff under the measured detector ACF
    tp.scene    = &clocks_.scene;     // ... with intervals through the current scene-time mapping
    tracker_.set_params(tp);

    // Tracks ← live instances: centre from the fit, XY cov from the belief's position covariance Σ.
    std::vector<rc::TrackView> tracks;
    tracks.reserve(fitter_->instances().size());
    for (auto& [id, inst] : fitter_->instances())
    {
        rc::TrackView t;
        t.id = id;
        const auto& s = inst.model.state();
        t.xy = {s.cx, s.cy};
        if (inst.ai2_initialized)
        {
            // Gate on the belief's position covariance (+ localization chain) so association uses the
            // Mahalanobis innovation S = P + R²I, not the Euclidean fallback (matters for multi-instance).
            t.cov = track_xy_cov(inst);
            t.has_cov = true;
        }
        tracks.push_back(t);
        inst.assigned_mask_idxs.clear();   // cleared; re-filled below with every slice associated this cycle
    }

    // Detections ← the current "bed" mask slices (carry the slice index for the assignment). Built EVERY
    // cycle from the packet (even a stale one): the tracker needs continuous detections so its birth CANDIDATES
    // mature over birth_frames consecutive cycles and so association stays live — gating this on mask freshness
    // wiped the candidates every stale cycle and NOTHING ever birthed. Re-fitting a stale mask is prevented
    // separately, in process_countable_node (per-instance frame_id gate), NOT here.
    // Only ZED-depth slices (depth_var==0) reach the tracker; ricoh (depth_var>0) is bearing-only and drives
    // the attention path (process_ricoh_bearings), never birth/associate/fit. Every ZED det is birthable.
    std::vector<rc::DetectionView> dets;
    const auto& pkt = mask_ingestor_->packet();
    // Plausibility params for the BIRTH-GATE (candidate-cloud "is this really a bed?" score). Built once.
    rc::CountableBeliefParams plaus_p;
    plaus_p.plaus_aspect_scale = cfg_.plaus_aspect_scale;
    plaus_p.plaus_size_scale   = cfg_.plaus_size_scale;
    plaus_p.plaus_height_min   = cfg_.plaus_height_min;
    plaus_p.plaus_height_soft  = cfg_.plaus_height_soft;
    plaus_p.plaus_fe_ref       = cfg_.plaus_fe_ref;
    plaus_p.plaus_fe_scale     = cfg_.plaus_fe_scale;
    plaus_p.prior_footprint_m  = cfg_.ai2_prior_footprint_m;
    plaus_p.prior_depth_m      = cfg_.ai2_prior_depth_m;
    plaus_p.prior_height_m     = cfg_.ai2_prior_height_m;
    plaus_p.prior_height_std   = cfg_.ai2_prior_height_std;
    plaus_p.prior_footprint_std = cfg_.ai2_prior_footprint_std;
    plaus_p.headboard_h_m      = cfg_.ai2_headboard_h_m;
    set_class_prior(plaus_p, cfg_);
    // ── Is this cycle a genuinely NEW observation? ────────────────────────────────────────────────────
    // The detections below are rebuilt EVERY cycle on purpose: a pending birth candidate that finds no matching
    // detection expires (instance_tracker.h swaps next_cand in), so skipping stale cycles would wipe every
    // candidate and nothing would ever birth. But PERSISTING a candidate and ACCRUING evidence into it are two
    // different things, and the old code did both — so `BirthFrames` counted COMPUTE CYCLES. At 10 Hz compute
    // against a ~9.5 Hz mask stream that meant one mask frame could be counted several times, and 8 "frames" was
    // well under a second of a single unchanging view. A YOLO false positive on a wall panel or a door easily
    // survives that. Below, a stale cycle contributes birth_evidence 0: the candidate is still matched and kept
    // alive, its streak simply does not grow. BirthFrames now means N distinct observations.
    // This is the birth-side instance of "repetition is not independence" — see [[existence-policy-unification]].
    const bool new_observation = pkt.valid and static_cast<long>(pkt.frame_id) > last_tracker_mask_frame_;
    if (new_observation)
        last_tracker_mask_frame_ = static_cast<long>(pkt.frame_id);
    // ET1 fix round 2: a new observation carries its capture in SCENE ms; the tracker weighs each candidate's look by the N_eff it
    // raises under the measured detector ACF (tp.look_acf), so BirthFrames is reached at the same N_eff at any rate, jitter or gap.
    // A repeat frame is not stamped (and its quality is 0 anyway).
    mask_new_wall_ms_ = new_observation ? pkt.timestamp_ms : 0;   // RAW stamp (fix round 3); the changed-object ghosts read the same look

    // This sensor's detectability, the ONLY thing the shared birth policy needs from the agent. Deliberately the
    // same numbers the removal side weights absence by: an object the ZED cannot resolve well enough to DELETE
    // is one it cannot resolve well enough to CREATE.
    const rc::birth::Detectability birth_detectability{cfg_.ai2_periph_ref,
                                                       cfg_.existence_absence_range_ref_m,
                                                       cfg_.existence_absence_range_power};

    if (pkt.valid)
        for (int i = 0; i < static_cast<int>(pkt.slices.size()); ++i)
        {
            const auto& sl = pkt.slices[i];
                // ★★ONLY THE FRONT RGB-D CAMERA MAY CREATE OR UPDATE AN OBJECT. `has_depth` is NOT that
                // question: once the producer began depth-filling ricoh masks from reprojected LiDAR it
                // publishes them as full 3D slices with has_depth = 1, so a 360° detection from BEHIND the
                // robot passed every guard written as `if (has_depth)`. Reported live on bottle_concept —
                // moving and cloning with the robot facing away, 3 m off. mask_source says which camera,
                // unambiguously, and the retina has been publishing it all along. A ricoh slice may
                // still CONFIRM a live instance or raise a proto-object to go and look
                // at; it may not move one. ★THE MECHANISM HERE IS THIS AGENT'S OWN
                // process_ricoh_bearings. (It used to say "NOT common/bearing_confirm"; that module was DELETED on
                // 2026-08-17 with no caller left — the pointer itself had become the wild goose chase it warned
                // about. The shared path is common/peripheral_channel.) The distinction that remains is
                // bottle/chair/door, which consume BEARING-ONLY slices (has_depth=false, azimuth).
                // This agent instead consumes ricoh slices that carry 3D points from the LiDAR
                // depth-fill. Both are the same channel; naming the wrong one sent an audit
                // which SLICE KIND each agent consumes — see peripheral_channel.h.
                // See MaskIngestor::MaskSlice::may_fit_geometry.
            if (sl.label != cfg_.concept_class or sl.support_end <= sl.support_begin or not sl.may_fit_geometry())
                continue;
            if (sl.depth_var > 0.0f)   // RICOH is BEARING-ONLY: never births/associates/fits — the tracker sees
                continue;              // ZED masks only. Ricoh drives the attention path (process_ricoh_bearings).
            rc::DetectionView dv;
            dv.xy = {sl.centroid.x(), sl.centroid.y()};
            dv.slice_index = i;
            dv.birthable = true;       // ZED only reaches here → always birthable
            // FUSED BIRTH: raise this detection's per-frame birth evidence by the residual SURPRISE MASS under it
            // (independent geometric corroboration). Saturating m/(m+ref) ∈ [0,1) → a real, unexplained-occupancy
            // detection matures in ~1-2 frames; a phantom (m≈0 → evidence 1.0) still serves the full debounce.
            // Off unless cfg_.birth_fusion AND the residual field was read this cycle. See birth_surprise_probe.h.
            if (cfg_.birth_fusion and residual_field_.valid())
            {
                const float m = rc::BirthSurpriseProbe::residual_mass_near(residual_field_, dv.xy.x(), dv.xy.y(),
                                                                           cfg_.birth_fusion_radius_m);
                const float s = m / (m + std::max(1e-3f, cfg_.birth_fusion_mass_ref));   // half-saturated at ref
                dv.birth_evidence = 1.0f + cfg_.birth_fusion_gain * s;
            }
            // BIRTH GATE — "is this really a bed?" on the raw candidate cloud. Scale the per-frame birth evidence
            // by the candidate's CLASS PROBABILITY: logit(π_cls) + the class evidence of the cloud's robust height
            // (z quantile 0.97 − 0.03), two-sided against "some other furniture". So a 70 cm cabinet or a 1.9 m
            // blackboard cloud accumulates slowly / never births, while a bed-shaped one births normally. It is a
            // probability (max ≈ 0.92, not 1), not a gate. See CountableBelief::candidate_plausibility.
            if (cfg_.countable_filter_enabled)
            {
                const auto cloud = slice_cloud(pkt, i);
                const float cand_plaus = rc::CountableBelief::candidate_plausibility(cloud, plaus_p);
                // pmb: the shape (height) evidence and the label prior are NOT in a candidate's r — FD1's false rate holds the label
                // confusion, and the class factor carries the shape after birth (review I6: counted once). base keeps its weighting.
                if (not cfg_.pmb_birth())
                    dv.birth_evidence *= cand_plaus;
                if (cfg_.countable_filter_log)
                    std::print("[{}-filter] birth cand slice={} plaus={:.3f} → birth_ev={:.3f}{}\n",
                               cfg_.concept_class, i, cand_plaus, dv.birth_evidence, cfg_.pmb_birth() ? " (pmb: not applied)" : "");
            }
            // ROOM ENVELOPE. A bed occupies room INTERIOR; a detection at or beyond the layout boundary is
            // already accounted for by the room model (masonry / the space beyond), so it must not read as
            // unexplained evidence for a new object. Continuous support ∈[0,1] — 0 outside, →1 once a bed's
            // centre could physically stand there — multiplied into the birth evidence exactly like the shape
            // plausibility above, so it delays/denies maturation rather than hard-vetoing the detection. This is
            // the birth-side twin of the belief's one-sided wall mixture component; 1.0 when no room polygon is
            // known. Fixes beds being born OUTSIDE the layout. See [[bed-room-envelope-birth]].
            const float support = fitter_->interior_support(dv.xy);
            dv.birth_evidence *= support;

            // ★MUTUAL EXCLUSION — no two objects occupy the same space (SHARED, common/exclusion). The room
            // envelope above asks "could a bed stand here at all"; this asks "is somebody else ALREADY
            // standing here". Both are continuous supports multiplied into the birth evidence, so a candidate
            // condensing onto another concept's object simply never accrues enough to mature — it is not
            // vetoed, it is unsupported. This is the defect that produced countable_2 on top of door_3
            // (16 cm apart, same width, same yaw): every agent refused to fit two of its OWN instances to one
            // object and none of them ever asked what a DIFFERENT concept had claimed.
            if (not foreign_claims_.empty())
            {
                const rc::geom::Footprint cand{dv.xy.x(), dv.xy.y(),
                                               cfg_.tracker_birth_width_m, cfg_.tracker_birth_depth_m, 0.0f};
                const rc::exclusion::Claim* who = nullptr;
                // A bed is born standing on the floor, so its band is [0, birth height]. A hood or a wall
                // unit above the candidate shares its footprint and none of its volume. A hanging class is born
                // in its class band [H − e, H] (birth_band).
                const auto [bz0, bz1] = birth_band();
                const float unclaimed = rc::exclusion::p_unclaimed(cand, foreign_claims_, &who, bz0, bz1);
                dv.birth_evidence *= unclaimed;
                if (unclaimed < 0.99f)
                    std::print("[{}-filter] birth cand slice={} CLAIMED by '{}' ({:.0f}%): birth_ev x{:.2f} -> {:.3f}\n",
                               cfg_.concept_class, i, who ? who->node : "?", 100.0f * (1.0f - unclaimed), unclaimed, dv.birth_evidence);
            }
            if (support < 0.99f and cfg_.countable_filter_log)
                std::print("[{}-filter] birth cand slice={} OUTSIDE/at layout edge: interior_support={:.3f} → birth_ev={:.3f}\n",
                           cfg_.concept_class, i, support, dv.birth_evidence);

            // ★SELF-BODY — the robot is an object too (common/self_body/self_body.h). Room envelope and foreign claims ask who
            // else stands here; neither knew the robot does. A mask on the robot's own top plate (the ZED's
            // bottom rows graze it) was born as countable_5, 0.19 m in front of the robot's centre. Continuous world
            // fraction of the slice's points, multiplied in like the two supports above.
            if (cfg_.birth_self_body)
            {
                const float world = slice_world_fraction(pkt, i);
                dv.birth_evidence *= world;
                if (world < 0.99f and cfg_.countable_filter_log)   // per-frame: behind the same log switch as the other filter prints
                    std::print("[{}-filter] birth cand slice={} ON THE ROBOT ({:.0f}% of points on the body): "
                               "birth_ev x{:.2f} -> {:.3f}\n",
                               cfg_.concept_class, i, 100.0f * (1.0f - world), world, dv.birth_evidence);
            }

            // MASK QUALITY → how much this ONE observation is worth toward creating an instance. The policy is
            // shared (common/instance_tracker/birth_evidence.h) so every concept agent births on the same terms;
            // this agent only supplies its sensor's detectability, built once above. A birth used to count every
            // mask equally, so the marginal `bed 0.53` blob on a wall in countable_1.png matured exactly as
            // fast as a clean 0.90 detection of the real bed, and a 7 m detection as fast as a 1.5 m one.
            // ★Birth is weighed by the UPDATE rule: a frame is worth, toward CREATING an object, the share of its information
            // the update itself would keep — fitter_->frame_weight (BB2): 1 when still, smoothly less while moving (the fresh
            // ego-motion common-mode), 0 only when truncated. No second, birth-only notion of "good enough", and no cut-off: the
            // binary moving-frame admissibility (AI2MovingUpdateCenterRadius) it replaces never let a low bed seen from near
            // accrue a look while the robot moved (task-BB1-report.md). On top: the observation's reliability (confidence · range).
            const float frame_w = fitter_->frame_weight(sl);
            const rc::birth::MaskQuality mq{sl.confidence, sl.range};
            const float quality = rc::birth::evidence(mq, birth_detectability, new_observation, frame_w);
            dv.birth_evidence *= quality;
            dv.wall_ms = mask_new_wall_ms_;

            if (cfg_.countable_filter_log)
                std::print("[{}-filter] birth cand slice={} weight={:.3f} (conf={:.2f} range={:.1f}m frame_w={:.3f} r={:.3f}){} → birth_ev={:.3f}\n",
                           cfg_.concept_class, i, quality, sl.confidence, sl.range, frame_w, sl.centroid_radius,
                           new_observation ? "" : " STALE(0)", dv.birth_evidence);
            dets.push_back(dv);
        }

    // Snapshot the ZED bed-detection centroids (room frame) for the birth-surprise fusion probe (read at the
    // compute() tail in log_birth_surprise). Cheap; only used when cfg_.birth_surprise_probe is on.
    last_countable_dets_xy_.clear();
    for (const auto& d : dets) last_countable_dets_xy_.push_back(d.xy);

    // WAIT: no usable outline for the working room ⇒ hold births (candidates keep their evidence; InstanceTracker).
    const bool hold = not fitter_->has_room_polygon();
    if (hold != births_held_)
        std::print("{}: [tracker] births {} — room {} {}\n", cfg_.agent_name, hold ? "HELD" : "released", room_node_id_,
                   hold ? "has no outline yet (or is still a proto)" : "outline arrived");
    births_held_ = hold;
    const auto res = tracker_.update(tracks, dets, cfg_.pmb_birth() or hold);   // pmb: the tracker only associates

    // ── BIRTH FRAGMENT: bank this observation's cloud against the candidate it fed ────────────────────
    // Runs BEFORE the birth loop below, so a candidate promoted this cycle has the promoting frame in its
    // burst too. Only genuinely new observations are banked: on a repeat frame_id the same cloud would be
    // re-added (harmless — it dedups) but n_obs/span would count our compute cadence instead of the sensor's,
    // which is exactly the confusion birth_evidence.h rule 1 exists to prevent.
    if (cfg_.birth_frag_enabled and pkt.valid and new_observation)
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
            if (res.cand_of_det[d] != 0)
                birth_frag_.accumulate(res.cand_of_det[d], slice_cloud(pkt, dets[d].slice_index),
                                       pkt.timestamp_ms, cfg_.birth_frag_cell_m,
                                       static_cast<std::size_t>(std::max(1, cfg_.birth_frag_max_pts)));
    birth_frag_.expire(res.expired_candidates);   // unconditional: frees bursts even if banking is disabled

    // Diagnostic (throttled, plus on any birth/death): reveals "1 slice" (upstream) vs "N slices, no birth".
    static int dbg = 0;
    const int n_assigned = static_cast<int>(std::count_if(res.assignment.begin(), res.assignment.end(),
                                                          [](int a){ return a >= 0; }));

    // EvidenceMonitor mask/tracker counters (merges are added in merge_overlapping_instances above).
    ev_g_.mask_frame_id = pkt.valid ? pkt.frame_id : -1;
    ev_g_.total_slices  = pkt.valid ? static_cast<int>(pkt.slices.size()) : 0;
    ev_g_.class_dets    = static_cast<int>(dets.size());
    ev_g_.assigned      = n_assigned;
    ev_g_.discarded     = static_cast<int>(dets.size()) - n_assigned;
    if (not cfg_.pmb_birth())
    {   // base: the births metric keeps its old meaning, tracker promotions (review N3); pmb counts the nodes it creates (below)
        ev_g_.births     += static_cast<int>(res.births.size());
        ev_g_.births_cum += static_cast<long>(res.births.size());
    }
    if (++dbg % 30 == 0 or not res.births.empty() or not res.deaths.empty())
    {
        std::print("[tracker] instances={} countable_dets={} assigned={} unassigned={} births={} deaths={}\n",
                   tracks.size(), dets.size(), n_assigned,
                   static_cast<int>(dets.size()) - n_assigned, res.births.size(), res.deaths.size());
        for (const auto& t : tracks)
            std::print("[tracker]   track id={} xy=({:.2f},{:.2f}) has_cov={}\n",
                       t.id, t.xy.x(), t.xy.y(), t.has_cov);
        for (const auto& d : dets)
            std::print("[tracker]   det slice={} xy=({:.2f},{:.2f})\n", d.slice_index, d.xy.x(), d.xy.y());
    }

    // DEATH: a bed is rigid, persistent furniture, so a long occlusion (no mask for many frames) is NOT
    // absence and must never retire it. The ONLY way a bed is removed is the MERGE operator (two beds
    // cannot share space) or the existence-removal channel. res.deaths is deliberately ignored.

    // ASSOCIATE: route every matched detection's mask slice to its instance (read in observe_slice()). With
    // multi_det_per_track a track may collect SEVERAL ZED slices → fused as sequential updates.
    for (int d = 0; d < static_cast<int>(dets.size()); ++d)
        if (res.assignment[d] >= 0)
        {
            const std::uint64_t id = tracks[res.assignment[d]].id;
            if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
                it->second.assigned_mask_idxs.push_back(dets[d].slice_index);
        }

    // BIRTH: spawn an instance from each promoted (persistently-unexplained) detection — but only if its
    // accumulated probation burst still reads as a bed once seen whole. The burst is used ONLY for that
    // decision; the model is seeded with the detection XY alone, because cold-start geometry is owned by
    // run_inference's lazy snap and seeding it from the burst measurably hurt (see the ★ note there).
    // ltom recall candidates, read once per cycle; a candidate taken by a birth leaves the list (take once).
    // The births of this cycle, either arm. pmb (countable_pmb.h): the masks no node explains update the undetected intensity and the
    // candidate Bernoullis; a candidate whose r passes ½ (★the flagged Bayes decision) is born at its mean. base: the tracker's streak.
    struct BirthReq { int det; Eigen::Vector3f c; std::optional<rc::countable::pmb::Promotion> pmb; std::uint64_t cand_id = 0; };
    std::vector<BirthReq> births;
    if (cfg_.pmb_birth())
    {
        if (not hold)
            for (const auto& pb : pmb_step(dets, res.assignment, tracks, new_observation, pkt.timestamp_ms))
                births.push_back({pb.det, Eigen::Vector3f(pb.xy.x(), pb.xy.y(), pkt.slices[dets[pb.det].slice_index].centroid.z()), pb});
    }
    else
        for (std::size_t k = 0; k < res.births.size(); ++k)
            births.push_back({res.births[k], pkt.slices[dets[res.births[k]].slice_index].centroid, std::nullopt,
                              k < res.birth_cand_ids.size() ? res.birth_cand_ids[k] : 0});
    // A pmb promotion that does not become a node returns its mass to the room's intensity (review M4).
    const auto give_back = [&](const BirthReq& b)
    {
        if (b.pmb)
            if (const auto g = pmb_grids_.find(room_node_id_); g != pmb_grids_.end())
                rc::countable::pmb::CandidateStore::give_back(g->second, *b.pmb);
    };

    std::vector<rc::RecallCand> recall_cands;
    if (not births.empty())
    {
        std::set<std::string> live_names;
        for (const auto& n : G->get_nodes_by_type("object"))
            if (n.name().starts_with(cfg_.concept_class + "_")) live_names.insert(n.name());
        // Only when the birth parent (latched room) IS the current room ltom publishes under (rc::recall_room).
        if (const auto room = rc::recall_room(room_node_id_, rc::room::current_room(*G)))
            recall_cands = rc::recall_candidates(*G, *room, cfg_.concept_class, static_cast<std::uint32_t>(G->get_agent_id()),
                                                 scene_graph_->identity_last(), live_names);
    }
    for (const auto& b : births)
    {
        const int d = b.det;
        const Eigen::Vector3f& c = b.c;

        // base: the probation burst (pmb has none — its evidence is the candidate's r).
        std::optional<rc::Burst> burst;
        if (not b.pmb and cfg_.birth_frag_enabled and b.cand_id != 0)
        {
            burst = birth_frag_.take(b.cand_id);
            // LOCAL CONSISTENCY δ: observations too far apart in time are not one view of one object, so the
            // union is not a surface. The birth still stands (the streak matured) — only the cloud is dropped.
            if (burst and not rc::BirthFragment::span_ok(*burst, cfg_.birth_frag_delta_ms))
            {
                std::print("[{}-filter] burst SPAN {} ms > delta {} ms → not locally consistent, "
                           "falling back to default birth geometry\n",
                           cfg_.concept_class, burst->span_ms(), cfg_.birth_frag_delta_ms);
                burst.reset();
            }
        }

        // Room containment at BIRTH (shared rule). A bed stands against a wall: tolerance = half its prior
        // footprint (a physical dimension). After the burst take, so a refused candidate's banked cloud is released.
        {
            const auto verdict = rc::room::birth_verdict(fitter_->room_polygon(), Eigen::Vector2f(c.x(), c.y()),
                                                         0.5f * std::max(cfg_.ai2_prior_footprint_m, cfg_.ai2_prior_depth_m));
            std::print("{}: [tracker] birth at ({:.2f},{:.2f}) room {} — {}\n", cfg_.agent_name, c.x(), c.y(), room_node_id_,
                       verdict == rc::room::BirthVerdict::Admit ? "inside"
                     : verdict == rc::room::BirthVerdict::Suppress ? "OUTSIDE — suppressed" : "no outline — deferred");
            if (verdict != rc::room::BirthVerdict::Admit) { give_back(b); continue; }
        }

        // ADMISSION on the whole burst. The same plausibility already applied per-frame as an evidence
        // multiplier, but re-run on the union — where the z-range finally spans the object instead of one
        // partial view, so it stops penalising real beds — and read as a DECISION. A refused birth never
        // reaches DSR; without this the mis-detection is created and must be retracted later by
        // apply_class_factor, and in this agent `res.deaths` is ignored so that is the only way back out.
        if (burst and cfg_.countable_filter_enabled and cfg_.birth_admit_plausibility > 0.0f)
        {
            const float plaus = rc::CountableBelief::candidate_plausibility(burst->pts, plaus_p);
            if (plaus < cfg_.birth_admit_plausibility)
            {
                std::print("[{}-filter] BIRTH REFUSED at ({:.2f},{:.2f}): burst plaus={:.3f} < {:.3f} "
                           "({} pts over {} obs, {} ms)\n",
                           cfg_.concept_class, c.x(), c.y(), plaus, cfg_.birth_admit_plausibility,
                           burst->pts.size(), burst->n_obs, burst->span_ms());
                ++ev_g_.births_refused;
                ++ev_g_.births_refused_cum;
                // Recorded like a birth so a refusal is attributable to the same place + viewpoint.
                log_phantom_event("BIRTH_REFUSED", 0, "", c.x(), c.y(), nullptr, "");
                continue;
            }
        }

        // RESURRECTION: only chooses which identity the newborn takes (birth stays tracker-only). MAP over
        // {recalled candidates, new} on position alone; measurement cov = DetectionNoiseM^2 I (the tracker's R).
        std::optional<rc::Resurrect> resurrect;
        float resurrect_p = 0.f;
        if (not recall_cands.empty())
        {
            const float area = (fitter_->has_room_polygon() ? rc::polygon_area(fitter_->room_polygon()) : 0.f);
            rc::recall::Params rp{cfg_.recall_pi_move, cfg_.recall_log_prior_new};
            if (area > 0.f) rp.room_area_m2 = area;
            else if (not warned_recall_area_)
            {
                warned_recall_area_ = true;
                std::print(stderr, "{}: [recall] no room polygon — using the default room area {} m2\n", cfg_.agent_name, rp.room_area_m2);
            }
            if (const auto pick = rc::choose_recall(Eigen::Vector2f(c.x(), c.y()), cfg_.tracker_detection_noise_m, recall_cands, rp))
            {
                resurrect = pick->who;
                resurrect_p = pick->p;
            }
        }
        // pmb: the node is published with the candidate's r as its occupancy existence and as obj_exist_prob (the label prior is not
        // multiplied in again); the first fit (this same cycle: the birth slice is assigned below) brings the prior-only covariance.
        // base: as before (L = 0, no P at creation).
        const float L_birth = b.pmb ? std::clamp(std::log(b.pmb->r / (1.0f - b.pmb->r)), -cfg_.existence_logodds_max, cfg_.existence_logodds_max) : 0.0f;
        const float p_birth = b.pmb ? b.pmb->r : std::numeric_limits<float>::quiet_NaN();
        const auto new_id = scene_graph_->create_instance_from_detection(c, room_node_id_, resurrect, p_birth);
        if (new_id == 0) give_back(b);
        else if (b.pmb) { ++ev_g_.births; ++ev_g_.births_cum; }   // pmb: counted once the node exists (review M4, N3)
        if (new_id != 0 and resurrect)
        {
            const auto what = std::format("uid={} p={:.3f}", resurrect->uid, resurrect_p);
            std::print("{}: [tracker] RESURRECT {}_{} {}\n", cfg_.agent_name, cfg_.concept_class, resurrect->n, what);
            log_phantom_event("RESURRECT", new_id, "", c.x(), c.y(), nullptr, what);
        }
        if (new_id != 0 and not resurrect) born_new_ids_.insert(new_id);   // K2b: a candidate for the identity link
        if (new_id != 0)
        {
            if (b.pmb)
            {
                fitter_->note_birth(new_id, Eigen::Vector2f(c.x(), c.y()), L_birth);
                birth_slices_[new_id] = dets[d].slice_index;   // the first fit runs on the birth mask THIS cycle
                std::print("{}: [pmb] BIRTH {} id={} r={:.3f} (> 1/2, the Bayes decision) L={:.2f} published P(exists)={:.3f}\n",
                           cfg_.agent_name, cfg_.concept_class, new_id, b.pmb->r, L_birth, p_birth);
            }
            else
                fitter_->note_birth(new_id, Eigen::Vector2f(c.x(), c.y()));
            // ★SENIORITY IS OBSERVED AT BIRTH, not inferred later (common/exclusion). Birth is the only moment
            // at which "who was here first" is actually seen; resolving it on some later cycle would have a
            // real bed, standing legitimately beside a real cabinet, wake up after a RESTART, find the
            // cabinet already present, and declare ITSELF the junior. An instance we did not create this run
            // stays senior by default — the rule can fail to catch a collision, never invent one.
            if (auto it = fitter_->instances().find(new_id); it != fitter_->instances().end())
                it->second.exclusion.resolve_at_birth({c.x(), c.y(), cfg_.tracker_birth_width_m,
                                                       cfg_.tracker_birth_depth_m, 0.0f}, foreign_claims_,
                                                      birth_band().first, birth_band().second);
            // Shadow-mode birth record (CONCEPT_AGENT_LIFECYCLE.md §4.2): captures the place AND the
            // viewpoint that produced it, so a phantom that dies young is attributable to both.
            log_phantom_event("BIRTH", new_id, "", c.x(), c.y(), nullptr, "");
        }
    }

    // Per-instance ZED-slice count for the EvidenceMonitor. Every assigned slice is a ZED detection now
    // (ricoh is bearing-only and never reaches assigned_mask_idxs), so this is just the assignment count.
    for (auto& [id, inst] : fitter_->instances())
        inst.dbg_n_zed_slices = static_cast<int>(inst.assigned_mask_idxs.size());
}


// A removed node's remaining existence goes back to the undetected intensity (review N5): removal is a decision, and the mass it
// leaves (P ≈ the removal boundary) is still a belief about that place. pmb only; its PHD r·N(x̂, Σ_xy).
void SpecificWorker::pmb_return_mass(const rc::CountableInstance& inst)
{
    if (not cfg_.pmb_birth() or not inst.ai2_initialized) return;
    const auto g = pmb_grids_.find(room_node_id_);
    if (g == pmb_grids_.end()) return;
    const auto& st = inst.model.state();
    const auto& S = inst.ai2_belief.covariance();
    Eigen::Matrix2f P; P << S(0, 0), S(0, 1), S(1, 0), S(1, 1);
    const float r = inst.p_exists();
    if (std::isfinite(r)) g->second.add_mass({st.cx, st.cy}, P, r);
}

// ─── PMB1: existence with undetected objects (countable_pmb.h) ─────────────────────────────────────────────────────────
// One NEW mask frame: the masks that no node explains and that sit beyond Tracker.BirthMinSepM of every node (the existing
// anti-duplicate separation, still a gate — see the PMB1 report) feed the candidate Bernoullis; the room's undetected intensity
// decays wherever the camera resolves it. Returns the candidates whose r passed ½ this frame.
std::vector<rc::countable::pmb::Promotion> SpecificWorker::pmb_step(const std::vector<rc::DetectionView>& dets,
                                                                    const std::vector<int>& assignment,
                                                                    const std::vector<rc::TrackView>& tracks, bool new_observation,
                                                                    std::uint64_t stamp_ms)
{
    namespace pmb = rc::countable::pmb;
    if (room_node_id_ == 0 or not fitter_->has_room_polygon())
        return {};
    // The class's prior box and the grid's resolution (★a numerical resolution, flagged in countable_pmb.h: the prior's short side).
    const auto [bz0, bz1] = birth_band();
    const float prior_d = cfg_.ai2_prior_depth_m > 0.0f ? cfg_.ai2_prior_depth_m : cfg_.ai2_prior_footprint_m;   // ≤0 = square
    const pmb::ClassBox box{cfg_.ai2_prior_footprint_m, prior_d, bz0, bz1};
    const float cell = std::min(cfg_.ai2_prior_footprint_m, prior_d);
    auto& grid = pmb_grids_[room_node_id_];
    grid.set_polygon(fitter_->room_polygon(), cell);
    if (not pmb_table_)
    {
        std::string why;
        pmb_table_ = pmb::load_detection_table(cfg_.mask_pd_table_path, cfg_.concept_class, &why);   // checked at load: present
        if (not pmb_table_) { std::print(stderr, "{}: [pmb] {}\n", cfg_.agent_name, why); return {}; }
    }
    pmb::Rates rates;
    rates.pd = *pmb_table_; rates.lambda_fa = pmb_table_->clutter_rate; rates.lambda_new = cfg_.link_lambda_new;
    if (room_node_id_ != pmb_room_)
    {   // The old room's candidates go back into the old room's intensity (review M2). A VISIT — λ_new objects of the class arriving,
        // the rate's own unit — is counted only when the robot has LOOKED at some other room since it last looked at this one: a
        // latch that flaps at a door, with no mask frame evaluated elsewhere, is not a visit (review M2, fixed; no time constant).
        if (const auto old = pmb_grids_.find(pmb_room_); old != pmb_grids_.end()) pmb_store_.recycle_all(old->second);
        else pmb_store_.recycle_all(grid);
        const auto seen = pmb_last_look_.find(room_node_id_);
        const bool visit = seen == pmb_last_look_.end() or std::ranges::any_of(pmb_last_look_, [&](const auto& kv)
                           { return kv.first != room_node_id_ and kv.second > seen->second; });
        if (visit) grid.arrive(rates.lambda_new);
        pmb_room_ = room_node_id_;
        std::print("{}: [pmb] room {} entered — undetected {} expected {:.3f} (λ_new {:.2f} per visit, a GUESS) over {:.1f} m²\n",
                   cfg_.agent_name, room_node_id_, cfg_.concept_class, grid.total(), rates.lambda_new, grid.area());
    }
    if (not new_observation)
        return {};   // no new mask frame: no evidence of any kind (a repeated frame is not a new look)
    // Elapsed time (review N1; ET1): the mask channel's own StreamClock on RAW capture stamps, intervals through the current scene-time
    // mapping (rc::capture::SceneTime, the agent's clocks_.scene). Unknown scene time ⇒ no evidence this frame ("do nothing rather than
    // guess", ET1). The detector correlation between this frame and the previous one is the class's MEASURED ACF at that interval.
    const float dt_s = pmb_mask_clock_.advance(stamp_ms, clocks_.scene);
    if (not clocks_.scene.known() or pmb_mask_clock_.last_out_of_order)
        return {};
    // cfg_.look_acf IS the MASK channel's ACF (mask_acf_by_time.csv); FX1's lidar_look_acf / rgb_look_acf belong to the carve and the
    // contour channels and are never read here — pmb's evidence is the mask detector's alone.
    rates.acf = &cfg_.look_acf;
    rates.rho = (dt_s > 0.0f and cfg_.look_acf.valid()) ? float(cfg_.look_acf(dt_s)) : 0.0f;   // −1 (first frame) ⇒ no previous: independent
    pmb_last_look_[room_node_id_] = ++pmb_look_seq_;

    // The camera this frame (room frame; ts 0 on the main thread, the InnerEigen ownership rule in CLAUDE.md).
    pmb::View v;
    const auto sensor = zed_sensor_model();
    if (not sensor.complete() or not inner_eigen_)
        return {};
    v.hfov = sensor.hfov_rad;
    // The known furniture blocks the line of sight (occlusion HOLDS, review I7): this class's own instances and every other
    // concept's claims, with their vertical bands (a claim with no height blocks every band).
    for (const auto& [id, inst] : fitter_->instances())
    {
        const auto& st = inst.model.state();
        const rc::geom::Footprint fp{st.cx, st.cy, st.w, st.h, st.yaw};
        const auto cn = rc::geom::corners(fp);
        const auto span = inst.ai2_belief.params().span();
        v.occluders.push_back({{cn[0], cn[1], cn[2], cn[3]}, span.z0(st.countable_height), st.countable_height});
    }
    std::vector<pmb::Confuser> confusers;
    for (const auto& cl : foreign_claims_)
    {
        const auto cn = rc::geom::corners(cl.fp);
        v.occluders.push_back({{cn[0], cn[1], cn[2], cn[3]}, cl.z0, cl.z1});
        // The class-confusion term: another concept's object this detector reads as this class (FD1's counts, in the table). The
        // claim's class is its node-name prefix (the fleet's naming, "<class>_<n>"). A mask on it lands anywhere on its footprint.
        const auto us = cl.node.rfind('_');
        if (us == std::string::npos) continue;
        const auto it = pmb_table_->confusion.find(cl.node.substr(0, us));
        if (it == pmb_table_->confusion.end()) continue;
        const float c = std::cos(cl.fp.yaw), sn = std::sin(cl.fp.yaw);
        Eigen::Matrix2f Rm; Rm << c, -sn, sn, c;
        const Eigen::Matrix2f S = Rm * Eigen::Vector2f(cl.fp.w * cl.fp.w / 12.0f, cl.fp.h * cl.fp.h / 12.0f).asDiagonal() * Rm.transpose();
        confusers.push_back({cl.id, {cl.fp.cx, cl.fp.cy}, S, cl.fp.w, cl.fp.h, cl.z0, cl.z1, it->second.p, it->second.rho});
    }
    const auto T = rc::cached_rt(inner_eigen_, rc::room::current_room_frame(*G), "zed", 0);
    if (not T.has_value())
        return {};
    v.cam = {static_cast<float>((*T)(0, 3)), static_cast<float>((*T)(1, 3))};
    v.heading = static_cast<float>(std::atan2((*T)(1, 1), (*T)(0, 1)));   // the camera's +Y is its optical axis (countable_projection.cpp)

    std::vector<pmb::Det> pd;
    std::vector<int> det_of;
    const float var = cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m;
    for (int d = 0; d < static_cast<int>(dets.size()); ++d)
    {
        // pmb: no BirthMinSepM gate (review M6, Fable Q11): a mask the tracker's gate left unassigned competes in the association
        // likelihood, where every node explains it in proportion to r P_D N (Known below) — not dropped while the intensity decays.
        if (assignment[d] >= 0 or not dets[d].birthable) continue;
        pd.push_back({dets[d].xy, dets[d].xy_var >= 0.0f ? dets[d].xy_var : var, dets[d].birth_evidence, dets[d].slice_index});
        det_of.push_back(d);
    }
    const float before = grid.total();
    // Every node competes for the masks its gate left out (countable_pmb.h, Known): its cov from the tracker's view, its P(exists).
    std::vector<pmb::Known> known;
    for (const auto& t : tracks)
    {
        float r = 1.0f;
        if (const auto it = fitter_->instances().find(t.id); it != fitter_->instances().end()) r = it->second.p_exists();
        known.push_back({t.xy, t.has_cov ? t.cov : Eigen::Matrix2f::Zero(), std::isfinite(r) ? std::clamp(r, 0.0f, 1.0f) : 1.0f});
    }
    auto res = pmb_store_.step(pd, grid, v, box, rates, cfg_.tracker_gate_mahalanobis, known, confusers, dt_s);
    for (auto& p : res.promoted) p.det = det_of[p.det];   // back to the caller's detection index
    ++pmb_frames_;
    if (not res.promoted.empty() or res.created > 0 or pmb_frames_ % 50 == 0)
        std::print("{}: [pmb] room {} undetected {} {:.3f} -> {:.3f} | view {:.1f} m² κ {:.4f}/m² | masks {} candidates {} (+{} new, {} recycled) | births {}\n",
                   cfg_.agent_name, room_node_id_, cfg_.concept_class, before, grid.total(), res.view_area, res.kappa,
                   pd.size(), pmb_store_.candidates().size(), res.created, res.recycled, res.promoted.size());
    return res.promoted;
}

// ─── The class factor of existence: "is this really a <class>?" ────────────────────────────────────

// existence = occupancy x class (spec 2026-11-14 countable class existence). The occupancy channels (sensor
// debounce, out-of-view HOLD) are untouched; this is the OTHER factor. Each fitted instance's likelihood-only
// (H, w, h) summary is scored against the class prior as Λ (nats, rc::countable::class_log_evidence), L_cls =
// logit(π_cls) + Λ − singleton, and the class factor removes an instance only on its own evidence, through the same
// RemovalPolicy and debounce as occupancy. The worker owns it because the singleton term needs ALL instances at
// once (a stronger sibling, by Λ, inhibits a weaker one by its own existence probability). Nothing is accumulated:
// L_cls is re-derived from the belief's summary on every MEASURED cycle, and an unmeasured cycle changes nothing.
void SpecificWorker::apply_class_factor()
{
    if (not cfg_.countable_filter_enabled)
        return;
    auto& insts = fitter_->instances();
    if (insts.empty())
        return;

    rc::CountableBeliefParams cp;   // only the class prior is read from it
    cp.prior_footprint_m = cfg_.ai2_prior_footprint_m;   cp.prior_depth_m        = cfg_.ai2_prior_depth_m;
    cp.prior_height_m    = cfg_.ai2_prior_height_m;      cp.prior_height_std     = cfg_.ai2_prior_height_std;
    cp.prior_footprint_std = cfg_.ai2_prior_footprint_std;
    cp.headboard_h_m     = cfg_.ai2_headboard_h_m;
    set_class_prior(cp, cfg_);
    const auto prior = cp.class_shape_prior();

    // Judge the CURRENT fitted shape, but ONLY on a cycle that actually MEASURED it: matched_frames advances solely
    // inside run_inference, so comparing it with class_seen_frames admits exactly the cycles that took a geometric
    // update. Re-scoring a frozen belief every cycle is the SAME evidence counted N times (it deleted well-fitted
    // beds with no sensor evidence at all, [[chair-flip-acc-repetition-defect]]). A diverged mis-detection that
    // coasts out of view sits until it is looked at; the silhouette channel HOLDs out of the FoV and raises
    // wants_verification, the designed answer: send the robot to LOOK, never delete what it has not seen.
    std::vector<std::uint64_t> ids;
    std::vector<float>         lambda, p_product;
    std::vector<char>          measured;
    for (auto& [id, inst] : insts)
    {
        if (not inst.ai2_initialized) continue;   // only fitted instances participate (shape evidence is meaningful)
        const bool m = (inst.matched_frames != inst.class_seen_frames and not inst.dbg_gated);
        inst.class_belief.set_max(cfg_.existence_logodds_max);
        inst.existence.set_max(cfg_.existence_logodds_max);
        float lam = inst.class_lambda;            // unmeasured: the last Λ (it still ranks siblings)
        if (m)
        {
            inst.class_seen_frames = inst.matched_frames;
            lam = rc::countable::class_log_evidence(inst.ai2_belief.size_likelihood(), prior, cfg_.class_alt_std_m);
        }
        ids.push_back(id); lambda.push_back(lam); p_product.push_back(inst.p_exists()); measured.push_back(m);
    }
    if (ids.empty())
        return;

    const auto steps = rc::countable::class_factor_step(lambda, p_product, cfg_.class_p_label_true, cfg_.singleton_inhibition);

    // The SAME policy the occupancy debounce uses (rc::exist::RemovalPolicy): a second, weaker streak on the same
    // kind of belief would fire first and silently mask any fix applied to the first (existence_belief.h).
    rc::exist::RemovalPolicy policy;
    policy.logodds_max   = cfg_.existence_logodds_max;
    policy.removal_prob  = cfg_.existence_removal_prob;
    policy.remove_frames = static_cast<float>(cfg_.existence_remove_frames);   // nominal looks (≡ N_eff* at unit weight)

    std::vector<std::uint64_t> doomed;
    for (std::size_t k = 0; k < ids.size(); ++k)
    {
        const auto it = insts.find(ids[k]);
        if (it == insts.end()) continue;
        auto& inst = it->second;
        // A freshly-born instance gets the belief's warm-up grace, so a young genuine one is never retired before it
        // has accrued its own shape evidence. A channel may only EXECUTE a removal it has ARGUED for (argued_against).
        // ET1: warm-up and the debounce in nominal looks (MatchedFramesBeforeAging, ExistenceRemoveFrames), not frames
        const bool warm = inst.matched_looks >= static_cast<float>(cfg_.matched_frames_before_aging);   // nominal looks ≡ N_eff*
        const bool doom = rc::countable::apply_class_step(inst.class_belief, inst.class_debounce, inst.class_lambda,
                                                          measured[k] != 0, warm, lambda[k], steps[k], policy,
                                                          inst.fit_looks.span);
        if (measured[k] and cfg_.countable_filter_log)
            std::print("[{}-class] {} occL={:.2f} clsL={:.2f} Λ={:+.2f} p={:.2f} streak={:.1f}\n",
                       cfg_.concept_class, inst.node_name, inst.existence.logodds(), inst.class_belief.logodds(),
                       inst.class_lambda, inst.p_exists(), inst.class_debounce.streak);
        if (doom)
            doomed.push_back(ids[k]);
    }

    ev_g_.removals     += static_cast<int>(doomed.size());
    ev_g_.removals_cum += static_cast<long>(doomed.size());
    for (const std::uint64_t id : doomed)
    {
        std::print("{}: [{}-class] removing id={} — its shape is argued against as a {} "
                   "(or it is out-competed by a stronger one)\n", cfg_.agent_name, cfg_.concept_class, id, cfg_.concept_class);
        if (const auto it = fitter_->instances().find(id); it != fitter_->instances().end()) pmb_return_mass(it->second);
        retire_instance(id);
    }
}


// ─── Ricoh 360 peripheral attention (bearing-only) ───────────────────────────────────────────────

// Ricoh 360 as PERIPHERAL ATTENTION. A ricoh detection's DIRECTION (bearing from the robot) is reliable even
// when its centroid/range is biased, so we use ONLY that: associate a ricoh bearing to an existing bed if the
// bearing falls within that bed's angular extent (its circumscribed radius over its range — a physical size,
// not a tuned gate). A ricoh bearing that NO bed explains is UNASSIGNED → an attention target ("there is
// something bed-like in that direction that the ZED hasn't confirmed; seek a ZED view there"). Never births,
// never fits — that is the ZED's job. This is step 1–3 of the peripheral→saccade→foveal design; the controller
// consuming the target (turn the ZED to the bearing) is step 4.
void SpecificWorker::process_ricoh_bearings()
{
    // Peripheral (ricoh-360) channel. gather → associate → confirm → what is left is ATTENTION: the whole
    // sequence is SHARED (rc::peripheral::run_cycle). Only the track list and the confirm sink are bed's.
    ricoh_attention_targets_.clear();
    if (not inner_eigen_ or not mask_ingestor_ or not fitter_)
        return;
    const auto rtb = rc::cached_rt(inner_eigen_, rc::room::current_room_frame(*G), "body", 0);   // robot pose in room
    if (not rtb.has_value())
        return;
    const Eigen::Vector2f robot_xy{static_cast<float>(rtb.value()(0, 3)),
                                   static_cast<float>(rtb.value()(1, 3))};

    std::vector<rc::peripheral::TrackRef> tracks;
    tracks.reserve(fitter_->instances().size());
    for (const auto& [id, inst] : fitter_->instances())
    {
        const auto& st = inst.model.state();
        tracks.push_back({id, {st.cx, st.cy}, 0.5f * std::sqrt(st.w * st.w + st.h * st.h)});
    }

    const auto out = rc::peripheral::run_cycle(
        mask_ingestor_->packet(), cfg_.concept_class, robot_xy, tracks,
        {.detect_conf        = cfg_.ricoh_attention_conf,
         .angular_margin_rad = cfg_.ricoh_attention_angle_margin_rad,
         .range_band_m       = cfg_.ricoh_attention_range_band_m},
        [&](const rc::peripheral::Confirm& cf)
        {
            // A MATCH IS EVIDENCE: confirm-only, e_free hard 0, so this channel can only push L up. A ricoh
            // miss charges nothing — see the note on run_cycle for why there is no on_miss.
            if (not cfg_.ricoh_confirm_enabled)
                return;
            auto& insts = fitter_->instances();
            if (const auto it = insts.find(cf.track_id); it != insts.end())
            {
                rc::exist::SensorModel sm;
                sm.detection_prob = cfg_.ricoh_confirm_detection_prob;
                sm.clutter_prob   = cfg_.ricoh_confirm_clutter_prob;
                const auto ev = rc::exist::mask_evidence(std::clamp(cf.confidence, 0.0f, 1.0f),
                                                         /*e_free=*/0.0f, /*n_detectable=*/1, sm);
                it->second.existence.integrate(ev, sm.detection_prob);
            }
        });

    ricoh_attention_targets_ = out.attention;
    ev_g_.ricoh_attention    = static_cast<int>(ricoh_attention_targets_.size());
    // Both counts: gathered vs unassigned. Zero attention with non-zero dets means the channel is WORKING
    // and everything it saw matched — the opposite conclusion from zero of both.
    fitter_->set_ricoh_counts(static_cast<int>(out.n_dets), ev_g_.ricoh_attention);
}



// ─── Detector truth table (rc::probe) ─────────────────────────────────────────────────────────────
//
// One row per cycle per live instance: WHERE the robot was standing, HOW the object projected, and what
// the detector did. See common/detect_probe/detect_probe.h for why each column exists — in short, the
// existing ai2 log can say "no mask this cycle" but cannot say from how many DISTINCT viewpoints, nor
// with what score it fired, nor whether the detector actually saw the object and named it something
// else. Those three gaps are what make a miss unattributable today.
//
// ★WHY THE ROBOT POSE IS THE POINT. Absence is integrated as if every frame were an independent trial.
// It is not — a miss from a pose repeats at 20 Hz from that same pose, so standing still manufactures
// ~100 refutations of a single look. Without (rx,ry,rtheta) that hypothesis cannot even be TESTED, so
// this column is the one that unblocks the whole question.
void SpecificWorker::log_detect_probe()
{
    if (cfg_.detect_probe_csv_path.empty() or not fitter_ or not mask_ingestor_)
        return;
    if (not rc::probe::ensure_open(detect_probe_csv_, cfg_.detect_probe_csv_path))
        return;

    // Pose is REQUIRED, not optional-with-a-fallback: a row whose viewpoint silently defaulted to the
    // origin would cluster with every other failed lookup and invent a viewpoint that never existed.
    // No pose ⇒ no row.
    if (not inner_eigen_)
        return;
    const auto rtb = rc::cached_rt(inner_eigen_, rc::room::current_room_frame(*G), "body", 0);
    if (not rtb.has_value())
        return;
    const auto& Tb = rtb.value();
    const float rx = static_cast<float>(Tb(0, 3)), ry = static_cast<float>(Tb(1, 3));
    const float rtheta = static_cast<float>(std::atan2(Tb(1, 0), Tb(0, 0)));
    float cam_z = static_cast<float>(Tb(2, 3));
    if (const auto rtz = rc::cached_rt(inner_eigen_, rc::room::current_room_frame(*G), "zed", 0); rtz.has_value())
        cam_z = static_cast<float>(rtz.value()(2, 3));

    const auto& pkt = mask_ingestor_->packet();
    int n_all = 0, n_my = 0;
    if (pkt.valid)
        for (const auto& sl : pkt.slices)
        {
            if (not sl.is_zed()) continue;   // the ZED is the detector this file is about
            ++n_all;
            if (sl.label == cfg_.concept_class) ++n_my;
        }

    for (const auto& [id, inst] : fitter_->instances())
    {
        const auto& s = inst.model.state();
        rc::probe::Sample row;
        row.cycle    = inst.processed_cycles;
        row.node     = inst.node_name;
        row.stamp_ms = inst.dbg_pkt_ts_ms;
        row.rx = rx; row.ry = ry; row.rtheta = rtheta; row.cam_z = cam_z;
        row.ocx = s.cx; row.ocy = s.cy;
        row.ocz = rc::countable::VerticalSpan{cfg_.vertical_extent_m}.zc(s.countable_height);
        row.range_m       = inst.last_range;
        row.roi_fill      = inst.roi_fill;
        row.roi_fill_h    = inst.roi_fill_h;
        row.roi_fill_v    = inst.roi_fill_v;
        row.roi_valid     = inst.roi_valid;
        row.obliquity_cos = inst.dbg_obliquity_cos;
        row.trunc_frac    = inst.last_trunc_frac;
        row.p_detect      = inst.dbg_ex_pdetect;
        row.p_exists_prior = inst.existence.p_exists();   // PRIOR: this runs before the update below
        // ★THE LABEL, and it is not det_alive. detection_alive LATCHES across frames (measured on hood:
        // 1 in 9432/9432 rows, still 1 at frames_since_det=6172), so as an outcome it is degenerate and
        // fit_envelope correctly refuses to fit it. The per-cycle outcome is "a mask arrived THIS cycle".
        row.fired = (inst.frames_since_detection == 0);
        row.conf  = row.fired ? inst.last_mask_confidence : 0.0f;
        row.n_my = n_my; row.n_all = n_all;
        row.sibling = rc::probe::nearest_other_label(pkt, cfg_.concept_class, {s.cx, s.cy});
        rc::probe::append(detect_probe_csv_, row);
    }
}
