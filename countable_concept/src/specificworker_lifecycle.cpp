/*
 * specificworker_lifecycle.cpp — SpecificWorker's instance-lifecycle + ricoh-attention methods.
 *
 * Split from specificworker.cpp (same class, separate translation unit) to keep the orchestrator lean. Owns:
 *  - run_instance_tracker        : the ONLY birth/associate/merge path — gathers the inputs and supplies the graph hooks of
 *                                  rc::countable::trk::run_cycle (countable_tracker_cycle.h: merge sweep, InstanceTracker, births),
 *  - process_ricoh_bearings      : ricoh-360 bearing-only PERIPHERAL ATTENTION (never births/fits).
 */

#include <limits>
#include "specificworker.h"
#include "rc_build_id.h"   // RC_BUILD_ID: generated at build time (cmake/build_id.cmake; TR1 review I3) — only this TU sees it

#include "../../common/peripheral_channel/peripheral_channel.h"   // THE shared ricoh path
#include "../../common/detect_probe/detect_probe.h"   // rc::probe — the detector's truth table (SHARED)
#include "../../common/capture_clock/mask_detection_table.h"   // rc::capture::detection_table_or_generic

#include "../../common/existence_belief/existence_belief.h"   // rc::exist — peripheral CONFIRM-ONLY
#include "countable_geometry.h"   // rc::geom::footprint_overlap_ratio
#include "../../common/track/merge_instances.h"   // rc::track::merge_overlapping — the SHARED merge sweep
#include "countable_merge_explain.h"   // WF1: keep the instance the latest look is more probable under
#include "countable_pmb.h"   // PMB1: undetected intensity + candidate Bernoullis
#include "countable_existence_model.h"   // EX1: the one existence model (the deletion rule)
#include "../../common/instance_tracker/birth_evidence.h"   // rc::birth — the SHARED CREATE policy
#include "../../common/reported/report_nodes.h"             // rc::reported::open_reports
#include "../../common/exclusion/exclusion.h"               // rc::exclusion — the SHARED no-two-objects rule
#include "../../common/robot_footprint/robot_footprint.h"   // rc::RobotFootprint — the robot's own silhouette
#include "countable_latent_inputs.h"   // rc::kZedYoloBoundaryStdM (the shape gate's edge variance)
#include "../../common/self_body/self_body.h"                                // rc::self_body — a point on the robot is not a bed

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "../../common/recall_match/recall_candidates.h"   // ltom recall: resurrect a remembered bed at birth
#include "../../common/recall_match/recall_resolved.h"    // RO1: has ltom stated its offers for this room yet?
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
    p.set_span(cfg.birth_span());                       // where the box stands at birth (the birth height evidence reads it)
}
// The class's size prior as the class factor scores with it; nothing but the prior is read from the result.
rc::CountableBeliefParams class_prior_params(const rc::CountableConfig& cfg)
{
    rc::CountableBeliefParams cp;
    cp.prior_footprint_m = cfg.ai2_prior_footprint_m;   cp.prior_depth_m        = cfg.ai2_prior_depth_m;
    cp.prior_height_m    = cfg.ai2_prior_height_m;      cp.prior_height_std     = cfg.ai2_prior_height_std;
    cp.prior_footprint_std = cfg.ai2_prior_footprint_std;
    cp.headboard_h_m     = cfg.ai2_headboard_h_m;
    set_class_prior(cp, cfg);
    return cp;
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
void SpecificWorker::retire_instance(std::uint64_t id, bool merged)
{
    if (auto it = fitter_->instances().find(id); it != fitter_->instances().end())
    {
        remember_own_death(id, it->second, merged);   // RO5: class removal is an in-room death; FM1: a merge leaves no memory of its own
        teardown_consumers(it->second);
    }
    fitter_->forget_node(id);
    G->delete_node(id);
}

// RO5 (common/recall_match/own_deaths.h): an in-room death is offered back as a recall candidate AT ONCE, by its owner, until
// ltom's offer of the same uid stands — a birth at that spot inside ltom's poll + owner-grace gap took a fresh uid (store2 chair_28,
// store3w chair_8). Read before the node goes: the uid is on the node; the place is the belief's room-frame mean and covariance
// (what the tracker and recall use); the worth is this life's pooled published statements. Recorded under the working room.
void SpecificWorker::remember_own_death(std::uint64_t id, const rc::CountableInstance& inst, bool merged)
{
    const auto node = G->get_node(id);
    if (not node) return;
    const auto uid = G->get_attrib_by_name<object_uid_att>(node.value());
    if (not uid) return;
    rc::RecallCand c;
    c.cand.uid = uid.value();
    c.n = static_cast<int>(uid.value() & rc::kUidNumberMask);
    c.cand.mu = {inst.model.state().cx, inst.model.state().cy};
    // Round 1: an instance not yet fitted is known to its birth seed (the detection noise R, as the tracker gates it), and one that died
    // before its first published statement is worth what the owner believes of it with no evidence yet: its current P(exists), i.e.
    // the class prior (not "unstated").
    c.cand.cov = inst.ai2_initialized ? track_xy_cov(inst)
                                      : Eigen::Matrix2f(Eigen::Matrix2f::Identity() * (cfg_.tracker_detection_noise_m * cfg_.tracker_detection_noise_m));
    // FM1: the belief AT DEATH, not the life's time-average; a merged-away or never-measured node is no separate memory
    // (rc::death_log_prior).
    const auto lp = rc::death_log_prior(merged, inst.matched_looks, inst.p_exists());
    if (not lp)
    {
        std::print("{}: [recall] own death {} uid={} — {}: no memory of its own\n", cfg_.agent_name, inst.node_name, c.cand.uid,
                   merged ? "merged into the survivor" : "never measured");
        return;
    }
    c.cand.log_prior = *lp;
    own_deaths_.record(room_node_id_, c);
    std::print("{}: [recall] own death {} uid={} at ({:.2f},{:.2f}) p_final {:.3f} — a candidate until ltom offers it\n",
               cfg_.agent_name, inst.node_name, c.cand.uid, c.cand.mu.x(), c.cand.mu.y(), std::exp(*lp));
}

// The tracker's position covariance of an instance: the belief's (cx, cy) block's diagonal + the localisation chain's share (flag
// on: + 0, Σ already integrates e, spec 7c.7 b). ONE definition for the association gate and the merge's explanation key (WF1).
// An instance not yet initialised has no belief covariance: zero (the detection noise R alone).
Eigen::Matrix2f SpecificWorker::track_xy_cov(const rc::CountableInstance& inst) const
{
    if (not inst.ai2_initialized) return Eigen::Matrix2f::Zero();
    return rc::countable::trk::track_cov(inst.ai2_belief, inst.chain_cov_xx, inst.chain_cov_yy);   // TR1: the replay's own
}

// Data-driven multi-instance lifecycle (mirrors bottle_concept::run_instance_tracker). Beds are large
// static furniture, so birth_min_sep is wide, death is off, and overlaps merge. The only path that
// creates/associates bed instances. The merge sweep (physical exclusion) runs inside the cycle: trk::merge_sweep.

// TR1: the class config the lifecycle decisions read (countable_tracker_core.h), from cfg_ — the numbers run_instance_tracker
// read inline before (tracker params, the birth gate's plausibility params, detectability, the claim box, the burst, recall).
void SpecificWorker::fill_core_params()
{
    auto& p = core_params_;
    p.concept_class = cfg_.concept_class;
    p.gate_mahalanobis = cfg_.tracker_gate_mahalanobis;
    p.gate_fallback_m = cfg_.tracker_gate_fallback_m;
    p.detection_noise_m = cfg_.tracker_detection_noise_m;
    // ET1: BirthFrames in NOMINAL looks: at unit quality, u ≥ 8 ⇔ N_eff ≥ N_eff*(8) = cfg_.neff_of(8) under this class's ACF (logged at
    // startup); the quality weights keep it reachable only in this form (fix round 3; the ET1 report)
    // ET1 review M3: not a timeout of this agent — tracks are never retired by the tracker (removal is the existence belief's), and
    // a pending candidate expires on the first tracker cycle whose packet holds no matching detection: an event, not a count.
    // Birth A/B (Tracker.BirthModel): base = the tracker's streak to BirthFrames; pmb = countable_pmb.h, the tracker only associates.
    // WF1 round 1 (review I3): the assignment cost is the detection's negative log-likelihood under each instance, ½(m² + ln|S|) — the
    // association's own model — not the raw m², under which a wide instance (a capped update's honest P̄ + ΔΔᵀ) out-bids a settled
    // neighbour for the neighbour's detections because it is wide (wall_attachment_test (f)). The gate stays m² ≤ 9.
    // ⚠ (re-review M6) the tracker's documented mixed scale: a track not yet ai2_initialized has no covariance and is costed by the
    // metric fallback r² ≥ 0, while a cov-bearing track's NLL can be negative, so on a contested detection every initialised track
    // outranks an uninitialised one. An instance is uninitialised only until its first fit (one cycle), so this is transient.
    p.birth_frames = cfg_.tracker_birth_frames;
    p.birth_min_sep_m = cfg_.tracker_birth_min_sep_m;
    p.look_acf = cfg_.look_acf;   // ET1: births on N_eff under the measured detector ACF
    p.birth_fusion = cfg_.birth_fusion;
    p.birth_fusion_gain = cfg_.birth_fusion_gain;
    p.birth_fusion_mass_ref = cfg_.birth_fusion_mass_ref;
    p.filter_enabled = cfg_.countable_filter_enabled;
    p.filter_log = cfg_.countable_filter_log;
    p.pmb = cfg_.pmb_birth();
    p.self_body = cfg_.birth_self_body;
    p.shape_gate = true;                                                        // spec 2026-12-14 rev 1 (bed fault c)
    p.shape_edge_var = rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM;   // the detector's measured boundary error
    p.one_question = cfg_.tracker_one_question;                                // spec 2026-12-26 one-question §4.1: explain before birth
    p.shape_envelope_bbox = true;                                               // spec 2026-12-25 §5: the gate scores the envelope of the belief's parts
    // Plausibility params for the BIRTH-GATE (candidate-cloud "is this really a bed?" score).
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
    p.plaus = plaus_p;
    // This sensor's detectability, the ONLY thing the shared birth policy needs from the agent. Deliberately the
    // same numbers the removal side weights absence by: an object the ZED cannot resolve well enough to DELETE
    // is one it cannot resolve well enough to CREATE.
    p.periph_ref = cfg_.ai2_periph_ref;
    p.absence_range_ref_m = cfg_.existence_absence_range_ref_m;
    p.absence_range_power = cfg_.existence_absence_range_power;
    p.birth_width_m = cfg_.tracker_birth_width_m;
    p.birth_depth_m = cfg_.tracker_birth_depth_m;
    const auto [bz0, bz1] = birth_band();
    p.band_z0 = bz0; p.band_z1 = bz1;
    p.frag_enabled = cfg_.birth_frag_enabled;
    p.frag_cell_m = cfg_.birth_frag_cell_m;
    p.frag_max_pts = cfg_.birth_frag_max_pts;
    p.frag_delta_ms = cfg_.birth_frag_delta_ms;
    p.admit_plausibility = cfg_.birth_admit_plausibility;
    p.prior_footprint_m = cfg_.ai2_prior_footprint_m;
    p.prior_depth_m = cfg_.ai2_prior_depth_m;
    p.recall_pi_move = cfg_.recall_pi_move;
    p.recall_log_prior_new = cfg_.recall_log_prior_new;
    p.merge_overlap = cfg_.tracker_merge_overlap;
    p.merge_clutter_rate = cfg_.merge_clutter_rate;   // RO5: measured, loaded and required at config load (countable_config.cpp)
    p.merge_split_prob = cfg_.tracker_merge_split_prob;
    p.merge_log_prior_two = cfg_.tracker_merge_log_prior_two;
    std::print("{}: [tracker] merge: clutter λ_fa = {:.4f} false masks/frame ({}), split prob {:.4f} (⚑), log prior two {:.2f}\n",
               cfg_.agent_name, p.merge_clutter_rate, cfg_.mask_pd_table_path, p.merge_split_prob, p.merge_log_prior_two);
}

// One tracker cycle: merge overlaps, build tracks from live instances (Mahalanobis gate on belief Σ) and
// detections from this frame's ZED "bed" slices, then apply the result (death / associate / birth). Ricoh
// slices are excluded here (bearing-only). This is the ONLY path that creates/associates bed instances.
// TR1: the cycle itself is rc::countable::trk::run_cycle (countable_tracker_cycle.h) — the same orchestration the replay and the
// test run; this function gathers the cycle's inputs (what needs the graph is computed here, per slice) and supplies the hooks
// (the graph side effects); with Model.ReplayDump on, the record run_cycle returns goes to the tracker tape.
void SpecificWorker::run_instance_tracker()
{
    namespace trk = rc::countable::trk;
    if (not core_params_filled_) { fill_core_params(); core_params_filled_ = true; }   // the config is fixed after start (M1, M7)
    if (cfg_.replay_dump and not tracker_tape_tried_)
    {
        tracker_tape_tried_ = true;
        std::error_code ec;
        std::filesystem::create_directories("etc/replay", ec);
        const std::int64_t run = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string path = std::format("etc/replay/tracker_{}_{}.bin", cfg_.concept_class, run);
        tracker_tape_ = trk::TapeWriter::open(path);
        if (tracker_tape_)
        {
            tracker_tape_->params({cfg_.agent_name, run, core_params_, RC_BUILD_ID});
            std::print("{}: Model.ReplayDump: tracker tape {} (build {})\n", cfg_.agent_name, path, RC_BUILD_ID);
        }
        else
            std::print("{}: Model.ReplayDump: cannot create the tracker tape {} — running without it\n", cfg_.agent_name, path);
    }
    birth_slices_.clear();           // BM1: a birth slice indexes THIS cycle's packet only

    // Detections ← the current "bed" mask slices (carry the slice index for the assignment). Built EVERY
    // cycle from the packet (even a stale one): the tracker needs continuous detections so its birth CANDIDATES
    // mature over birth_frames consecutive cycles and so association stays live — gating this on mask freshness
    // wiped the candidates every stale cycle and NOTHING ever birthed. Re-fitting a stale mask is prevented
    // separately, in process_countable_node (per-instance frame_id gate), NOT here.
    // Only ZED-depth slices (depth_var==0) reach the tracker; ricoh (depth_var>0) is bearing-only and drives
    // the attention path (process_ricoh_bearings), never birth/associate/fit. Every ZED det is birthable.
    const auto& pkt = mask_ingestor_->packet();
    // ── Is this cycle a genuinely NEW observation? ────────────────────────────────────────────────────
    // The detections are rebuilt EVERY cycle on purpose: a pending birth candidate that finds no matching
    // detection expires (instance_tracker.h swaps next_cand in), so skipping stale cycles would wipe every
    // candidate and nothing would ever birth. But PERSISTING a candidate and ACCRUING evidence into it are two
    // different things, and the old code did both — so `BirthFrames` counted COMPUTE CYCLES. At 10 Hz compute
    // against a ~9.5 Hz mask stream that meant one mask frame could be counted several times, and 8 "frames" was
    // well under a second of a single unchanging view. A YOLO false positive on a wall panel or a door easily
    // survives that. A stale cycle contributes birth_evidence 0: the candidate is still matched and kept
    // alive, its streak simply does not grow. BirthFrames now means N distinct observations.
    // This is the birth-side instance of "repetition is not independence" — see [[existence-policy-unification]].
    const bool new_observation = pkt.valid and static_cast<long>(pkt.frame_id) > last_tracker_mask_frame_;
    if (new_observation)
        last_tracker_mask_frame_ = static_cast<long>(pkt.frame_id);
    // ET1 fix round 2: a new observation carries its capture in SCENE ms; the tracker weighs each candidate's look by the N_eff it
    // raises under the measured detector ACF (tp.look_acf), so BirthFrames is reached at the same N_eff at any rate, jitter or gap.
    // A repeat frame is not stamped (and its quality is 0 anyway).
    mask_new_wall_ms_ = new_observation ? pkt.timestamp_ms : 0;   // RAW stamp (fix round 3); the changed-object ghosts read the same look

    // The cycle's inputs. The per-slice numbers that need the graph or the fitter are computed HERE, only for a slice the
    // detection loop keeps (the core re-applies the same filters first), exactly where run_instance_tracker computed them:
    //  · ROOM ENVELOPE (interior_support): a detection at or beyond the layout boundary is explained by the room model, not by a new
    //    object; continuous support ∈[0,1], 1 with no polygon. [[bed-room-envelope-birth]]
    //  · SELF-BODY (world_fraction): the fraction of the slice's points NOT on the robot (common/self_body/self_body.h).
    //  · ADMISSIBILITY: the UPDATE rule — a frame the fit would refuse can never create an object.
    //  · FUSED BIRTH (residual_mass): residual surprise mass under the detection (birth_surprise_probe.h), when fusion is on and the
    //    field was read this cycle.
    // The ★comments on each factor (★ONLY THE FRONT RGB-D CAMERA MAY CREATE OR UPDATE AN OBJECT; ★MUTUAL EXCLUSION; the BIRTH GATE;
    // MASK QUALITY) sit with the code that applies them, rc::countable::trk::build_detections.
    trk::CycleIn in;
    in.cycle = ++tracker_cycle_;
    in.pkt_valid = pkt.valid;
    in.frame_id = static_cast<std::int64_t>(pkt.frame_id);
    in.stamp_ms = pkt.timestamp_ms;
    in.new_observation = new_observation;
    in.room_id = room_node_id_;
    in.has_polygon = fitter_->has_room_polygon();
    // RO1: births wait until ltom has stated its offers for the working room. The candidates are read only in the birth cycle, so a
    // birth in the gap between "the robot is in the room" and "ltom has offered for it" would take a fresh uid and duplicate the
    // remembered object. Known = no live ltom, latched != current (no candidate is read), or its statement stands under the room
    // (rc::births_may_proceed: bounded by ltom's poll, it states every room). No timeout: the statement is an event, and the track keeps its evidence meanwhile.
    in.recall_known = rc::births_may_proceed(*G, room_node_id_, rc::room::current_room(*G));
    in.polygon = fitter_->room_polygon();
    in.claims = foreign_claims_;
    in.support_cands = fitter_->support_candidates();   // OF1 Task 8: empty unless the class rests_on (the birth's marginalised weighting)
    in.room_area_m2 = fitter_->support_room_area_m2();
    if (pkt.valid)
        for (int i = 0; i < static_cast<int>(pkt.slices.size()); ++i)
        {
            const auto& sl = pkt.slices[i];
            if (sl.label != cfg_.concept_class) continue;
            trk::SliceIn s;
            s.index = i;
            s.label = sl.label;
            s.confidence = sl.confidence;
            s.range = sl.range;
            s.depth_var = sl.depth_var;
            s.support_ok = sl.support_end > sl.support_begin;
            s.may_fit = sl.may_fit_geometry();
            s.centroid = sl.centroid;
            if (s.support_ok and s.may_fit and not (sl.depth_var > 0.0f))
            {
                s.points = slice_cloud(pkt, i);
                s.frame_weight = fitter_->frame_weight(sl);   // BB2: the birth is weighed by the update rule (continuous)
                s.interior_support = fitter_->interior_support({sl.centroid.x(), sl.centroid.y()});
                if (cfg_.birth_self_body) s.world_fraction = slice_world_fraction(pkt, i);
                if (cfg_.birth_fusion and residual_field_.valid())
                    s.residual_mass = rc::BirthSurpriseProbe::residual_mass_near(residual_field_, sl.centroid.x(), sl.centroid.y(),
                                                                                 cfg_.birth_fusion_radius_m);
            }
            in.slices.push_back(std::move(s));
        }

    // The graph side of the cycle. A local class has the member function's access (its private members).
    struct Hooks
    {
        SpecificWorker& w;
        const rc::MaskIngestor::MasksPacket& pkt;
        std::vector<rc::countable::pmb::Promotion> pmb_of;   // parallel to the birth requests (pmb only)
        std::vector<rc::RecallCand> recall_offered;
        int dbg_n = 0;

        std::vector<trk::InstIn> snapshot()
        {   // the instances BEFORE the merge, in map order, with each engine stream's position (only when taping: it costs a walk)
            std::vector<trk::InstIn> v;
            if (w.tracker_tape_ and not w.tracker_tape_->dead())
                for (const auto& [id, inst] : w.fitter_->instances()) v.push_back(trk::inst_in(id, inst));
            return v;
        }
        // Physical-exclusion invariant: two beds cannot share space (the merge sweep, SHARED common/track; the counter is the
        // dashboard's, filled here as rc::track::merge_overlapping did).
        std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>& last, float area)
        {
            auto m = trk::merge_sweep(w.fitter_->instances(), last, area, w.core_params_, [&](std::uint64_t keep, std::uint64_t drop, float ratio)
            {
                std::print("{}: [tracker] MERGE id={} into id={} (P(one object) {:.2f}: one_or_two)\n", w.cfg_.agent_name, drop, keep, ratio);
                auto& insts = w.fitter_->instances();   // before the retire: it erases `drop`
                if (const auto k = insts.find(keep), d = insts.find(drop); k != insts.end() and d != insts.end())
                {
                    k->second.history.absorb(d->second.history); k->second.history.merged_birth();
                    rc::countable::take_answers(k->second, rc::countable::carried_of(d->second));   // whichever of the two is kept
                }
                w.retire_instance(drop, true);   // FM1: the same object as `keep`
            });
            w.ev_g_.merges += static_cast<int>(m.size());
            w.ev_g_.merges_cum += static_cast<long>(m.size());
            return m;
        }
        std::vector<rc::TrackView> tracks()
        {
            std::vector<rc::TrackView> t;
            t.reserve(w.fitter_->instances().size());
            for (auto& [id, inst] : w.fitter_->instances())
            {
                t.push_back(trk::track_view(id, inst, w.core_params_.shape_envelope_bbox));
                inst.assigned_mask_idxs.clear();   // cleared; re-filled in on_tracked with every slice associated this cycle
            }
            return t;
        }
        // step 3d: the visible part's centroid as the track's predicted detection (nullopt ⇒ the centre)
        std::optional<rc::PredictedDetection> predict_detection(int slice_index, const rc::TrackView& t) const
        {
            const auto& insts = w.fitter_->instances();
            const auto it = insts.find(t.id);
            return it == insts.end() ? std::nullopt : w.fitter_->predicted_detection(it->second, slice_index);
        }
        // a person said there is no such object there
        bool denied(const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm) const
        { return trk::is_denied(w.class_view_.denials, w.room_name_, d, look, mm, w.core_params_); }
        // explain before birth (core_params_.one_question): the merge's answer for this track against the detection as a seed
        double p_one(const rc::TrackView& t, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm) const
        {
            const auto& insts = w.fitter_->instances();
            const auto it = insts.find(t.id);
            return it == insts.end() ? std::numeric_limits<double>::quiet_NaN()
                                     : trk::p_one_seed(trk::merge_track(it->second, w.core_params_), d, look, mm, w.core_params_);
        }
        void on_hold(bool hold)
        {
            if (hold != w.births_held_)
                std::print("{}: [tracker] births {} — room {} {}\n", w.cfg_.agent_name, hold ? "HELD" : "released", w.room_node_id_,
                           hold ? "has no outline yet (or is still a proto), or ltom has not stated its offers for it" : "outline and ltom's statement arrived");
            w.births_held_ = hold;
        }
        void on_tracked(const trk::CycleIn&, const std::vector<rc::DetectionView>& dets, const rc::TrackerResult& res,
                        const std::vector<rc::TrackView>& tracks)
        {
            // Snapshot the ZED detection centroids (room frame) for the birth-surprise probe (compute() tail).
            w.last_countable_dets_xy_ = w.lifecycle_.last_dets_xy;
            // Diagnostic (throttled, plus on any birth/death): reveals "1 slice" (upstream) vs "N slices, no birth".
            static int dbg = 0;
            const int n_assigned = static_cast<int>(std::count_if(res.assignment.begin(), res.assignment.end(),
                                                                  [](int a){ return a >= 0; }));
            // EvidenceMonitor mask/tracker counters (merges are added in merge above).
            w.ev_g_.mask_frame_id = pkt.valid ? pkt.frame_id : -1;
            w.ev_g_.total_slices  = pkt.valid ? static_cast<int>(pkt.slices.size()) : 0;
            w.ev_g_.class_dets    = static_cast<int>(dets.size());
            w.ev_g_.assigned      = n_assigned;
            w.ev_g_.discarded     = static_cast<int>(dets.size()) - n_assigned;
            if (not w.cfg_.pmb_birth())
            {   // base: the births metric keeps its old meaning, tracker promotions (review N3); pmb counts the nodes it creates
                w.ev_g_.births     += static_cast<int>(res.births.size());
                w.ev_g_.births_cum += static_cast<long>(res.births.size());
            }
            if (++dbg % 30 == 0 or not res.births.empty() or not res.deaths.empty())
            {
                std::print("[tracker] instances={} countable_dets={} assigned={} unassigned={} births={} deaths={}\n",
                           tracks.size(), dets.size(), n_assigned,
                           static_cast<int>(dets.size()) - n_assigned, res.births.size(), res.deaths.size());
                for (const auto& t : tracks)
                    std::print("[tracker]   track id={} xy=({:.2f},{:.2f}) has_cov={}\n", t.id, t.xy.x(), t.xy.y(), t.has_cov);
                for (const auto& d : dets)
                    std::print("[tracker]   det slice={} xy=({:.2f},{:.2f})\n", d.slice_index, d.xy.x(), d.xy.y());
            }
            // EXPLAIN BEFORE BIRTH: one line per detection the merge's question gave to an existing node (spec one-question §4.1)
            for (int d = 0; d < static_cast<int>(dets.size()); ++d)
                if (res.explained[d])
                {
                    const int a = res.assignment[d];
                    // the node that explains it: the assigned one, else (the track was already used) the best P(one) is in res.p_one
                    std::print("{}: [tracker] EXPLAIN det={} id={} P(one)={:.2f} T={:.1f} k={:.1f}\n", w.cfg_.agent_name, d,
                               a >= 0 ? tracks[a].id : 0ull, res.p_one[d], a >= 0 ? res.assign_T[d] : std::numeric_limits<float>::quiet_NaN(),
                               a >= 0 ? res.assign_k[d] : std::numeric_limits<float>::quiet_NaN());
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
                    if (auto it = w.fitter_->instances().find(id); it != w.fitter_->instances().end())
                        it->second.assigned_mask_idxs.push_back(dets[d].slice_index);
                }
        }
        // pmb (countable_pmb.h): the masks no node explains update the undetected intensity and the candidate Bernoullis; a
        // candidate whose r passes ½ (★the flagged Bayes decision) is born at its mean.
        std::vector<trk::BirthReq> pmb_births(const trk::CycleIn& in, const std::vector<rc::DetectionView>& dets,
                                              const rc::TrackerResult& res, const std::vector<rc::TrackView>& tracks)
        {
            std::vector<trk::BirthReq> r;
            for (const auto& pb : w.pmb_step(dets, res.assignment, tracks, in.new_observation, pkt.timestamp_ms))
            {
                r.push_back({pb.det, Eigen::Vector3f(pb.xy.x(), pb.xy.y(), pkt.slices[dets[pb.det].slice_index].centroid.z()), true, 0});
                pmb_of.push_back(pb);
            }
            return r;
        }
        // ltom recall candidates, read once per cycle with a birth; a candidate taken by a birth leaves the list (take once).
        std::vector<rc::RecallCand> recall()
        {
            std::vector<rc::RecallCand> rc_;
            std::set<std::string> live_names;
            for (const auto& n : w.G->get_nodes_info_by_type("object"))
                if (n.name().starts_with(w.cfg_.concept_class + "_")) live_names.insert(n.name());
            // Only when the birth parent (latched room) IS the current room ltom publishes under (rc::recall_room).
            if (const auto room = rc::recall_room(w.room_node_id_, rc::room::current_room(*w.G)))
            {
                rc_ = rc::recall_candidates(*w.G, *room, w.cfg_.concept_class, static_cast<std::uint32_t>(w.G->get_agent_id()),
                                            w.scene_graph_->identity_last(), live_names, w.cfg_.class_p_label_true);   // XP1: unstated = π_cls
                rc_ = w.own_deaths_.with(*room, std::move(rc_));   // RO5: + this room's own deaths ltom does not offer yet
            }
            return rc_;
        }
        // BIRTH: the side effects of one decided birth (the decisions — burst, LOCAL CONSISTENCY δ, room containment at birth,
        // ADMISSION on the whole burst, RESURRECTION — are decide_births', explained at its code). The model is seeded with the
        // detection XY alone: cold-start geometry is owned by run_inference's lazy snap (see the ★ note there).
        std::uint64_t birth(const trk::BirthDecision& dcs, std::size_t k, const std::vector<rc::DetectionView>& dets)
        {
            const int d = dcs.req.det;
            const Eigen::Vector3f& c = dcs.req.c;
            const auto give_back = [&]   // a pmb promotion that does not become a node returns its mass (review M4)
            {
                if (dcs.req.pmb)
                    if (const auto g = w.pmb_grids_.find(w.room_node_id_); g != w.pmb_grids_.end())
                        rc::countable::pmb::CandidateStore::give_back(g->second, pmb_of[k]);
            };
            if (dcs.burst_span_dropped)
                std::print("[{}-filter] burst SPAN {} ms > delta {} ms → not locally consistent, "
                           "falling back to default birth geometry\n",
                           w.cfg_.concept_class, dcs.burst_span_ms, w.cfg_.birth_frag_delta_ms);
            std::print("{}: [tracker] birth at ({:.2f},{:.2f}) room {} — {}\n", w.cfg_.agent_name, c.x(), c.y(), w.room_node_id_,
                       dcs.fate == trk::BirthFate::suppressed ? "OUTSIDE — suppressed"
                     : dcs.fate == trk::BirthFate::deferred ? "no outline — deferred" : "inside");
            if (dcs.fate == trk::BirthFate::suppressed or dcs.fate == trk::BirthFate::deferred) { give_back(); return 0; }
            if (dcs.fate == trk::BirthFate::refused)
            {
                std::print("[{}-filter] BIRTH REFUSED at ({:.2f},{:.2f}): burst plaus={:.3f} < {:.3f} "
                           "({} pts over {} obs, {} ms)\n",
                           w.cfg_.concept_class, c.x(), c.y(), dcs.burst_plaus, w.cfg_.birth_admit_plausibility,
                           dcs.burst->pts.size(), dcs.burst->n_obs, dcs.burst->span_ms());
                ++w.ev_g_.births_refused;
                ++w.ev_g_.births_refused_cum;
                // Recorded like a birth so a refusal is attributable to the same place + viewpoint.
                w.log_phantom_event("BIRTH_REFUSED", 0, "", c.x(), c.y(), nullptr, "");
                return 0;
            }
            if (dcs.recall_area_defaulted and not w.warned_recall_area_)
            {
                w.warned_recall_area_ = true;
                std::print(stderr, "{}: [recall] no room polygon — using the default room area {} m2\n", w.cfg_.agent_name,
                           rc::recall::Params{}.room_area_m2);
            }
            const auto& resurrect = dcs.resurrect;
            // pmb: the node is published with the candidate's r as its occupancy existence and as obj_exist_prob (the label prior is
            // not multiplied in again); the first fit (this same cycle: the birth slice is assigned below) brings the prior-only
            // covariance. base: as before (L = 0, no P at creation).
            const float pmb_r = dcs.req.pmb ? pmb_of[k].r : 0.0f;
            const float L_birth = dcs.req.pmb ? std::log(pmb_r / (1.0f - pmb_r)) : 0.0f;   // EX1: no clamp (r ∈ (½, 1) is finite)
            const float p_birth = dcs.req.pmb ? pmb_r : std::numeric_limits<float>::quiet_NaN();
            rc::countable::support::State rest_r;                                           // empty unless the class rests_on
            const float rest_base = w.birth_base_at(Eigen::Vector2f(c.x(), c.y()), rest_r);   // OF1 Task 8: 0 unless the class rests_on
            const auto new_id = w.scene_graph_->create_instance_from_detection(c, w.room_node_id_, resurrect, p_birth, rest_base);
            if (new_id == 0) give_back();
            else if (dcs.req.pmb) { ++w.ev_g_.births; ++w.ev_g_.births_cum; }   // pmb: counted once the node exists (review M4, N3)
            if (new_id != 0 and resurrect)
            {
                w.own_deaths_.taken(resurrect->uid);   // RO5: take once
                const auto what = std::format("uid={} p={:.3f}", resurrect->uid, dcs.resurrect_p);
                std::print("{}: [tracker] RESURRECT {}_{} {}\n", w.cfg_.agent_name, w.cfg_.concept_class, resurrect->n, what);
                w.log_phantom_event("RESURRECT", new_id, "", c.x(), c.y(), nullptr, what);
            }
            if (new_id != 0 and not resurrect) w.born_new_ids_.insert(new_id);   // K2b: a candidate for the identity link
            if (new_id != 0)
            {
                if (dcs.req.pmb)
                {
                    w.fitter_->note_birth(new_id, Eigen::Vector2f(c.x(), c.y()), L_birth);
                    w.birth_slices_[new_id] = dets[d].slice_index;   // the first fit runs on the birth mask THIS cycle
                    std::print("{}: [pmb] BIRTH {} id={} r={:.3f} (> 1/2, the Bayes decision) L={:.2f} published P(exists)={:.3f}\n",
                               w.cfg_.agent_name, w.cfg_.concept_class, new_id, pmb_r, L_birth, p_birth);
                }
                else
                    w.fitter_->note_birth(new_id, Eigen::Vector2f(c.x(), c.y()));
                // ★SENIORITY IS OBSERVED AT BIRTH, not inferred later (common/exclusion). Birth is the only moment at which
                // "who was here first" is actually seen; resolving it on some later cycle would have a real bed, standing
                // legitimately beside a real cabinet, wake up after a RESTART, find the cabinet already present, and declare
                // ITSELF the junior. An instance we did not create this run stays senior by default — the rule can fail to catch
                // a collision, never invent one.
                // A RESTING newborn (OF1 review I1) resolves it per support hypothesis: under "rests on k" it stands on k's top and k's own
                // claim is not a competitor, so a cup born on its table is not that table's junior. Every other class: the plain band test.
                if (auto it = w.fitter_->instances().find(new_id); it != w.fitter_->instances().end())
                {
                    const rc::geom::Footprint bfp{c.x(), c.y(), w.cfg_.tracker_birth_width_m, w.cfg_.tracker_birth_depth_m, 0.0f};
                    if (not rest_r.r.empty())
                        it->second.exclusion.resolve_at_birth(rc::countable::support::support_hypotheses(
                            bfp, w.foreign_claims_, w.fitter_->support_candidates(), rest_r, w.birth_band().first, w.birth_band().second));
                    else
                        it->second.exclusion.resolve_at_birth(bfp, w.foreign_claims_, w.birth_band().first + rest_base,
                                                              w.birth_band().second + rest_base);
                }
                // Shadow-mode birth record (CONCEPT_AGENT_LIFECYCLE.md §4.2): captures the place AND the
                // viewpoint that produced it, so a phantom that dies young is attributable to both.
                w.log_phantom_event("BIRTH", new_id, "", c.x(), c.y(), nullptr, "");
            }
            return new_id;
        }
    } hooks{*this, pkt, {}, {}, 0};

    trk::CycleEv rec = trk::run_cycle(lifecycle_, std::move(in), core_params_, clocks_.scene, hooks);

    // Per-instance ZED-slice count for the EvidenceMonitor. Every assigned slice is a ZED detection now
    // (ricoh is bearing-only and never reaches assigned_mask_idxs), so this is just the assignment count.
    for (auto& [id, inst] : fitter_->instances())
        inst.dbg_n_zed_slices = static_cast<int>(inst.assigned_mask_idxs.size());

    if (tracker_tape_ and not tracker_tape_->dead())
        tracker_tape_->cycle(std::move(rec));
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
        // measured rows when the class has them, else the generic Jeffreys prior (owner 12-09; logged at config load)
        pmb_table_ = rc::capture::detection_table_or_generic(cfg_.mask_pd_table_path, cfg_.concept_class, nullptr, &why);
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
        v.occluders.push_back({{cn[0], cn[1], cn[2], cn[3]}, span.z0(st.countable_height), st.countable_height, inst.p_exists()});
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
    v.cam_z = static_cast<float>((*T)(2, 3));   // LS1: the visible share projects an occluder's shadow through the camera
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

// ─── What a person answered ───────────────────────────────────────────────────────────────────────

// One answer about an object of this agent, by the name it has now. What a "no" leaves at its place: poll_class_reports.
bool SpecificWorker::fold_answer(const rc::reported::Report& r, double nats, std::uint64_t stamp)
{
    const std::string name = r.target.substr(0, r.target.find('#'));
    auto& insts = fitter_->instances();
    const auto it = std::ranges::find_if(insts, [&](const auto& kv) { return kv.second.node_name == name; });
    if (it == insts.end())
    {
        std::print("{}: [answer] REFUSED {}: no such object here\n", cfg_.agent_name, rc::reported::encode_claim(r));
        return false;
    }
    auto& inst = it->second;
    if (not rc::countable::apply_answer(inst, r, {nats, stamp, cfg_.concept_class, class_prior_params(cfg_).class_shape_prior()})) return false;
    return true;
}

// P(a mask at xy is the thing at `where`) > ½, the merge's own comparison (is_denied's rule).
bool SpecificWorker::place_is_at(const rc::MergeTrack& where, const Eigen::Vector2f& xy, std::span<const Eigen::Vector2f> look) const
{
    const float area = fitter_ and fitter_->has_room_polygon() ? rc::polygon_area(fitter_->room_polygon()) : 0.0f;
    const auto mm = rc::countable::trk::merge_model(core_params_, area > 0.0f ? area : rc::recall::Params{}.room_area_m2);
    rc::DetectionView d;
    d.xy = xy;
    return rc::countable::trk::p_one_seed(where, d, look, mm, core_params_) > 0.5;
}

// The person's open answers about a class (LTOM's `ltom_report_*` nodes), once a second on the main thread. What they deny and what they
// give this agent is derived again each time (class_reports.h); an answer about an object held here is folded into it ONCE (its stamp).
// Answers about size, pose and existence are not read: their tests fail (ask-when-unsure step 2; read from step 4 on).
void SpecificWorker::poll_class_reports()
{
    namespace rep = rc::countable::reports;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    room_name_ = rc::room::name_of(*G, room_node_id_);
    if (class_reports_polled_ms_ != 0 and now_ms < class_reports_polled_ms_ + 1000) return;
    class_reports_polled_ms_ = now_ms;
    std::vector<rep::ClassReport> open;
    for (const auto& r : rc::reported::open_reports(*G))
        if (auto c = rep::class_report(r.report.predicate, r.report.target, r.nats, r.stamp)) open.push_back(std::move(*c));
    class_view_ = rep::view_of(open, cfg_.concept_class);

    std::string text = std::format("{} denied, {} given:", class_view_.denials.size(), class_view_.places.size());
    for (const auto& r : class_view_.about_mine) text += std::format(" {}{}", r.is ? "" : "not ", rc::reported::encode_class(r.claim));
    if (text != class_reports_text_) std::print("{}: [answer] open answers about my class: {}\n", cfg_.agent_name, class_reports_text_ = text);

    if (not core_params_filled_ or class_view_.about_mine.empty()) return;
    auto& insts = fitter_->instances();
    std::vector<std::uint64_t> ids;
    std::vector<rc::MergeTrack> held;
    for (const auto& [id, inst] : insts) { ids.push_back(id); held.push_back(rc::countable::trk::merge_track(inst, core_params_)); }
    const float area = fitter_->has_room_polygon() ? rc::polygon_area(fitter_->room_polygon()) : 0.0f;
    const auto mm = rc::countable::trk::merge_model(core_params_, area > 0.0f ? area : rc::recall::Params{}.room_area_m2);
    for (const auto& r : class_view_.about_mine)
    {
        if (r.claim.place->room != room_name_) continue;
        const int k = rep::object_at(rc::place_track(*r.claim.place), held, mm);
        if (k < 0) continue;
        const auto& inst = insts.at(ids[std::size_t(k)]);
        if (const auto* a = inst.answers.get(rc::ask::Asked::cls); a != nullptr and a->stamp >= r.stamp) continue;
        fold_answer({r.is ? rc::reported::Predicate::is_a : rc::reported::Predicate::is_not, inst.node_name + "#" + r.claim.cls}, r.nats, r.stamp);
    }
}

// ─── The class factor of existence: "is this really a <class>?" ────────────────────────────────────

// The published p(exists) is occupancy x class (spec 2026-11-14 countable class existence). The occupancy channels (sensor
// debounce, out-of-view HOLD) are untouched; this is the OTHER factor. Each fitted instance's likelihood-only
// (H, w, h) summary is scored against the class prior as Λ (nats, rc::countable::class_log_evidence), L_cls =
// logit(π_cls) + Λ − singleton, and the class factor REMOVES an instance only when its own posterior favours "not this
// class", sigma(L_cls) < 1/2 (owner 12-25); the debounce inside apply_class_step no longer removes. The worker owns it because the singleton term needs ALL instances at
// once (a stronger sibling, by Λ, inhibits a weaker one by its own existence probability). Nothing is accumulated:
// L_cls is re-derived from the belief's summary on every MEASURED cycle, and an unmeasured cycle changes nothing.
void SpecificWorker::apply_class_factor()
{
    if (not cfg_.countable_filter_enabled)
        return;
    auto& insts = fitter_->instances();
    if (insts.empty())
        return;

    const rc::CountableBeliefParams cp = class_prior_params(cfg_);
    const auto prior = cp.class_shape_prior();

    // Judge the CURRENT fitted shape, but ONLY on a cycle that actually MEASURED it: matched_frames advances solely
    // inside run_inference, so comparing it with class_seen_frames admits exactly the cycles that took a geometric
    // update. Re-scoring a frozen belief every cycle is the SAME evidence counted N times (it deleted well-fitted
    // beds with no sensor evidence at all, [[chair-flip-acc-repetition-defect]]). A diverged mis-detection that
    // coasts out of view sits until it is looked at; the silhouette channel HOLDs out of the FoV and the open P(exists) prices a
    // resolving look at I(E;Y) (EG1), the designed answer: send the robot to LOOK, never delete what it has not seen.
    std::vector<std::uint64_t> ids;
    std::vector<float>         lambda, p_product, said;   // said: a person's answer (countable_answers.h), NaN without one
    std::vector<char>          measured;
    for (auto& [id, inst] : insts)
    {
        if (not inst.ai2_initialized) continue;   // only fitted instances participate (shape evidence is meaningful)
        const bool m = (inst.matched_frames != inst.class_seen_frames and not inst.dbg_gated);
        inst.class_belief.set_max(std::numeric_limits<float>::infinity());   // EX1: no ±4 clamp; the hazard relaxes L_cls to π (countable_existence.cpp)
        float lam = inst.class_lambda;            // unmeasured: the last Λ (it still ranks siblings)
        if (m)
        {
            inst.class_seen_frames = inst.matched_frames;
            // OF1 Task 8: a RESTING instance's summary measures its TOP (H above the floor), so it is scored against THIS instance's
            // shape prior — the own height shifted by its staged base (CountableBeliefParams::class_shape_prior reads the span). Every
            // other class keeps the class-level prior above, unchanged (its span IS the class's).
            // Review I2: the base is the PRIOR-ONLY support readout at the instance's xy (sup::resting_class_log_evidence), not the span
            // staged from H — scoring H against a prior centred by H itself is an empirical-Bayes plug-in.
            if (inst.ai2_belief.params().span().rests_on() and cfg_.support_block.has_value())
            {
                std::vector<rc::countable::support::Candidate> local;
                rc::countable::support::RoomArea area;
                const auto cands = fitter_->weighing_candidates(local, area);
                lam = rc::countable::support::resting_class_log_evidence(inst.ai2_belief, cp, cands,
                                                                        rc::countable::support::class_height(*cfg_.support_block),
                                                                        area.m2, cfg_.class_alt_std_m);
            }
            else
                lam = rc::countable::class_log_evidence(inst.ai2_belief.size_likelihood(), prior, cfg_.class_alt_std_m);
        }
        said.push_back(rc::countable::weigh_class(inst, lam, m, 1.0 - inst.dbg_rho_cam));
        ids.push_back(id); lambda.push_back(lam); p_product.push_back(inst.p_exists()); measured.push_back(m);
    }
    if (ids.empty())
        return;

    // "The same data" (VO1): w_ij = P(i and j are ONE object), the merge sweep's own one_or_two on both position beliefs and this
    // look's detections. The sweep merges pairs with w > ½; the pairs left here are the ones it did not, and weight the exclusion.
    const std::size_t n_f = ids.size();
    std::vector<float> p_one;
    if (core_params_filled_ and n_f > 1)
    {
        p_one.assign(n_f * n_f, 0.0f);
        const float area_poly = fitter_->has_room_polygon() ? rc::polygon_area(fitter_->room_polygon()) : 0.0f;
        const rc::MergeModel mm = rc::countable::trk::merge_model(core_params_, area_poly > 0.0f ? area_poly : rc::recall::Params{}.room_area_m2);
        std::vector<rc::MergeTrack> mt;
        mt.reserve(n_f);
        for (const std::uint64_t id : ids) mt.push_back(rc::countable::trk::merge_track(insts.at(id), core_params_));
        for (std::size_t a = 0; a < n_f; ++a)
            for (std::size_t b = a + 1; b < n_f; ++b)
                p_one[a * n_f + b] = p_one[b * n_f + a] = float(rc::one_or_two(mt[a], mt[b], last_countable_dets_xy_, mm).p_one);
    }
    const auto steps = rc::countable::class_factor_step(lambda, p_product, cfg_.class_p_label_true, cfg_.cardinality_rate, p_one, said);

    // The SAME policy the occupancy debounce uses (rc::exist::RemovalPolicy): a second, weaker streak on the same
    // kind of belief would fire first and silently mask any fix applied to the first (existence_belief.h). The policy now only
    // feeds apply_class_step's internal state (class_belief, debounce); it no longer decides removal (class_keep does).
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
        // The class factor removes ONLY on its own evidence (owner 12-25): keep iff σ(L_cls) >= 1/2. apply_class_step still updates
        // class_belief / class_lambda / the debounce, but its verdict is not a deletion. The product P(occupied) x P(class) x in-room
        // is NOT tested here: a newborn is 0.5 x 0.8 = 0.4 and would die at birth; occupancy removes through its own channel.
        static_cast<void>(rc::countable::apply_class_step(inst.class_belief, inst.class_debounce, inst.class_lambda,
                                                          measured[k] != 0, warm, lambda[k], steps[k], policy,
                                                          inst.fit_looks.span));
        const bool doom = not rc::countable::class_keep(inst.class_belief.logodds());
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
        const auto cit = fitter_->instances().find(id);
        std::print("{}: [{}-class] removing id={}: P(class) < 1/2 (L_cls={:.2f})\n", cfg_.agent_name, cfg_.concept_class, id,
                   cit != fitter_->instances().end() ? cit->second.class_belief.logodds() : 0.0f);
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
        row.ocz = inst.ai2_belief.params().span().zc(s.countable_height);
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
