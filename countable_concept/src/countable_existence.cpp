/*
 * countable_existence.cpp — see countable_existence.h. Evidence-based bed removal (existence log-odds + debounce).
 */

#include "countable_existence.h"
#include "tick_timing.h"
#include "../../common/room_resolve/room_containment.h"   // rc::room::birth_verdict / out_of_room_logodds

#include "../../common/contour_edge/contour_edge_check.h"    // rc::edges — the classifier-free RGB check
#include "../../common/contour_edge/contour_depth_check.h"   // rc::edges — its metric half

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <print>
#include <utility>
#include <vector>

#include "countable_fitter.h"                                       // rc::CountableFitter (instances, silhouette)
#include "../../common/lidar_ingestor/concept_lidar_ingestor.h"                              // rc::ConceptLidarIngestor (per-plane sweeps)
#include "countable_shape_parts.h"                                // carve_parts_for (Model.ExistenceCarveParts)
#include "countable_model.h"                                       // CountableModel::TOP_THICKNESS / LEG_RADIUS
#include "../../common/existence_belief/existence_belief.h"    // rc::exist:: carve_box / mask_evidence / …
#include "../../common/detectability/detectability.h"          // rc::detect — the detector INVERSE model
#include "../../common/dashboard/evidence_monitor.h"           // rc::EvidenceGlobals

namespace rc {

// ─── Existence-based removal ─────────────────────────────────────────────────────────────────────

// Carve the LiDAR sweep(s) + silhouette against every bed footprint, integrate the per-instance existence
// log-odds, and remove the beds whose volume is demonstrably empty (debounced). See countable_existence.h.
void CountableExistence::update_and_remove(CountableFitter& fitter, ConceptLidarIngestor* lidar,
                                       bool fresh_masks, bool fresh_sweep, std::uint64_t mask_stamp_ms, std::uint64_t sweep_stamp_ms,
                                       EvidenceGlobals& ev_g,
                                       const std::function<void(std::uint64_t, const CountableInstance&)>& on_remove)
{
    // Decoupled cadence: the SILHOUETTE/mask channel integrates on a fresh MASK frame (camera clock), the LiDAR
    // free-space carve on a fresh SWEEP (LiDAR clock). Each accrues its evidence independently, so a camera-only
    // cycle still votes absence and a LiDAR-only cycle still carves free space. The removal debounce advances
    // only on an EVIDENCE cycle (when a channel actually integrated), so mixed sensor rates don't bias it.
    const std::vector<Eigen::Vector3f>* sweep = nullptr;
    Eigen::Vector3f origin = Eigen::Vector3f::Zero();
    if (fresh_sweep and lidar)
    {
        const auto& s = lidar->sweep_room();
        if (not s.empty()) { sweep = &s; origin = lidar->origin_room(); }
    }
    // Low bpearl sweep (own origin) — a second occupancy-only ray-set for the box carve (it strikes the bed
    // body low, where the high helios sweeps the upper part). Only staged while its feature is on.
    const std::vector<Eigen::Vector3f>* sweep_bp = nullptr;
    Eigen::Vector3f origin_bp = Eigen::Vector3f::Zero();
    if (fresh_sweep and lidar and cfg_.lidar_bpearl_precision > 0.0f)
    {
        const auto& sb = lidar->sweep_bpearl_room();
        if (not sb.empty()) { sweep_bp = &sb; origin_bp = lidar->origin_bpearl_room(); }
    }
    if (not fresh_masks and sweep == nullptr and sweep_bp == nullptr)   // no new evidence on any channel this cycle
        return;
    // ET1 fix round 2 (N1): each channel's looks on each instance's OWN history for that channel, at that channel's scene time
    // (rc::capture::LookHistory). FX1: each on its OWN measured ACF — the mask detector's, the LiDAR carve's, the RGB contour's
    // (CountableConfig::lidar_look_acf / rgb_look_acf); a class a channel's table does not measure borrows the mask's (logged).
    // (raw stamps; each history takes its intervals through the current scene-time mapping — fix round 3, C-a)

    rc::exist::SensorModel sm;
    sm.sensor_sigma_m = cfg_.existence_sensor_sigma_m;
    sm.detection_prob = cfg_.existence_detection_prob;
    sm.clutter_prob   = cfg_.existence_clutter_prob;

    // Absence-confidence vs range: a miss at long range is weak evidence of removal (the sensor likely could
    // not resolve the object). c = (range_ref/range)^power capped at 1 → 1 up close, →0 far. Scales the FREE
    // (absence) half only; occupancy stays fully informative. power 0 disables (constant 1).
    const auto absence_range_conf = [&](float range_m) -> float
    {
        const float rr = cfg_.existence_absence_range_ref_m;
        if (rr <= 0.0f or cfg_.existence_absence_range_power <= 0.0f) return 1.0f;
        return std::min(1.0f, std::pow(rr / std::max(range_m, 1e-3f), cfg_.existence_absence_range_power));
    };
    // ONE removal policy, shared (rc::exist::RemovalPolicy) so the debounce cannot drift again — it had
    // drifted three ways by 2026-08-10, and door paid for it with twelve deaths at fixated = 0.
    rc::exist::RemovalPolicy policy;
    policy.logodds_max       = cfg_.existence_logodds_max;
    policy.removal_prob      = cfg_.existence_removal_prob;
    policy.frame_correlation = cfg_.existence_frame_correlation;
    // ET1: RemoveFrames is in NOMINAL looks (u = N_nom⁻¹(N_eff)): at unit p_detect, u ≥ 15 ⇔ N_eff ≥ N_eff*(15) = cfg_.neff_of(15), the
    // count converted once under the class's ACF. The debounce weighs each look by p_detect, which only the nominal-look form keeps
    // reachable (fix round 3: Σ p·d_eff against N_eff* is unreachable on the persistent classes — see the ET1 report).
    policy.remove_frames     = static_cast<float>(cfg_.existence_remove_frames);


    std::vector<std::uint64_t> doomed;
    for (auto& [id, inst] : fitter.instances())
    {
        // How resolving THIS cycle's look was, in units of one ideal observation (0 => the sensor could not
        // have seen it from here even if it were present). Drives the removal debounce below.
        float cycle_p_detect = 0.0f;
        // Hoisted with it: the debounce advances only on an evidence cycle, but the DECISION is read
        // outside that block, so the two must not share a scope.
        bool  doomed_now = false;
        if (not inst.ai2_initialized) continue;
        inst.occ_delta_cycle = 0.0f;   // this cycle's pre-clamp existence increment (sum over every integrate below)
        rc::exist::arm(inst.existence, policy);
        float mask_look_eff = 0.0f;   // this evaluation's mask-channel look in nominal looks (the silhouette; the debounce reads it × p_detect)
        const auto& bs = inst.ai2_belief.state();
        const auto  span = inst.ai2_belief.params().span();   // the body's z-band: [0, H] or, hanging, [H − e, H]
        const auto& S  = inst.ai2_belief.covariance();
        const float surf_sigma = std::sqrt(std::max(0.0f, 0.5f * (S(0, 0) + S(1, 1))));   // footprint position σ

        // ROOM CONTAINMENT (shared, common/room_resolve/room_containment.h): P(bed outside its room) ≈ 0.
        // Tolerance = half its short side. The outline is a trusted nominal model ⇒ one IDEAL observation, as in chair.
        if (fitter.has_room_polygon()
            and rc::room::birth_verdict(fitter.room_polygon(), Eigen::Vector2f(bs.cx, bs.cy), 0.5f * std::min(bs.w, bs.h))
                == rc::room::BirthVerdict::Suppress)
        {
            // the containment look rides the channel that triggered this evaluation (the mask if fresh, else the LiDAR)
            const bool oor_mask = fresh_masks and mask_stamp_ms;
            auto& oor_h = oor_mask ? inst.ex_mask_looks : inst.ex_lidar_looks;
            const std::uint64_t oor_stamp = oor_mask ? mask_stamp_ms : sweep_stamp_ms;
            oor_h.add(oor_stamp, scene_, oor_mask ? cfg_.look_acf : cfg_.lidar_look_acf);   // each channel's own ACF (FX1)
            inst.existence.set_look_span(oor_h.span);
            inst.existence.integrate(1.0f, rc::room::out_of_room_logodds(false, cfg_.existence_out_of_room_gain));
            inst.occ_delta_cycle += inst.existence.last_increment();
            if (fitter.should_log(inst))
                std::print("[{}] [existence] OUTSIDE room at ({:.2f},{:.2f}) L={:.2f}\n",
                           inst.node_name, bs.cx, bs.cy, inst.existence.logodds());
            if (rc::exist::decide_removal(inst.existence, inst.existence_debounce, policy, 1.0f, oor_h.span).remove)
                doomed.push_back(id);
            continue;   // outside the room → no sensor evidence can rescue it; skip the normal channels
        }
        const bool observed = inst.frames_since_detection == 0;                      // fresh mask this cycle
        // ★★VIEWPOINT NOVELTY for the correlated-observation weighting. Both channels below integrate
        // through inst.existence, and a run of them from ONE robot pose is one observation repeated, not
        // N independent ones — measured on hood_1 as 169 absence cycles from FIVE positions inside 10 cm,
        // which took ex_p 0.959 -> 0.053. rho_eff already damps an AMBIGUOUS look; this damps a REPEATED
        // one, and the LiDAR needed it precisely because it sees well (rho*(1-p_detect) -> ~0.06 there).
        // Scale is the object's own angular half-size — no new constant. Observer = the LiDAR origin,
        // which is the robot; the camera rides the same body, so one call covers both channels.
        inst.existence.note_viewpoint(origin.x(), origin.y(), bs.cx, bs.cy,
                                      0.5f * std::hypot(bs.w, bs.h));
        bool integrated = false;

        // SILHOUETTE / MASK channel (pixel-level) — CAMERA clock: project the bedtop silhouette and compare,
        // per predicted-VISIBLE pixel, against the current YOLO foreground. Lit by a "bed" mask ⇒ occupancy
        // (holds L up); lit by NOTHING ⇒ predicted-but-absent (the "gone" signal, present EVEN WITH NO YOLO MASK);
        // lit by a NON-bed mask ⇒ occluded ⇒ HOLD (never false absence behind a nearer object). n_detectable==0
        // (out of FoV / fully occluded) ⇒ mask_evidence HOLDs.
        if (fresh_masks)
        {
            const auto t_sil = rc::sub_stage(&rc::TickTiming::ex_silhouette);   // [timing] silhouette channel
            const auto sil = fitter.compute_silhouette_existence(inst);
            inst.dbg_ex_sil_occ = sil.e_occ; inst.dbg_ex_sil_free = sil.e_free; inst.dbg_ex_sil_ndet = sil.n_detectable; inst.dbg_ex_sil_ntotal = sil.n_total;
            if (sil.n_detectable > 0)
            {
                // Observed-guard (mirrors the LiDAR hollow guard): if the bed was DETECTED by any sensor this
                // frame it is not gone, so suppress silhouette ABSENCE — a ZED false-negative, or a bed seen
                // only by the ricoh whose silhouette the ZED-based check can't confirm, must never vote it away.
                // Occupancy always counts. (The ricoh-projected silhouette, once the producer ships 360 mask
                // pixels, will let absence be judged in the ricoh view directly instead of relying on this guard.)
                // ★A frame that may not MOVE the geometry may not DESTROY the object either.
                // `dbg_gated` is the fit's own admissibility verdict for this frame (truncated mask, or the
                // robot moving with the mask off-centre). We already apply that rule to CREATE — birth accrues
                // only on admissible frames — and removal is the same decision with the opposite sign, so it
                // needs the same evidence standard. It did not have it, and that asymmetry is what deleted a
                // healthy bed in 5 seconds (etc/ai2_log.csv 19:55): the robot drove 2.28 m → 0.82 m, the
                // motion gate froze the belief at cycle 16, and from cycle 30 the frozen box no longer projected
                // onto the mask (socc 600 → 0 with npts still ~55000, i.e. the bed was plainly visible). Every
                // cycle that contributed removal evidence had gated=1. At 0.8 m a small pose-chain error is a
                // large pixel error, so a frozen belief cannot be checked against the image at all.
                //
                // ⚠Consequence to watch: a phantom is now only removable from an admissible viewpoint — still,
                // and reasonably framed. That is what the epistemic planner exists to produce, but it does mean
                // removal waits for a good look instead of happening while driving past.
                // ★★A STALE GATE VERDICT IS NOT A VERDICT. `dbg_gated` says "this frame may not move the
                // geometry", and a frame that may not move the object may not destroy it either — but
                // run_inference returns EARLY when no fresh mask arrives, so on exactly the cycles this
                // guard fires the flag was computed from whenever the object was LAST SEEN. A phantom has
                // no mask by definition, so its verdict freezes at that last look forever.
                //
                // Measured live (etc/ai2_log.csv, 2026-08-12): countable_2, a phantom, ran 6578 cycles
                // with npts = 0 on 95% of them and gated = 1 on 95% of them. Its final row reads
                // socc = 0, sfree = 678, sndet = 678 — 678 predicted-visible pixels and NOT ONE lit by a
                // bed mask — at p_detect 0.50 and central_frac 0.95, i.e. the robot centred on it and
                // seeing nothing. TOTAL absence evidence admitted over its whole life: 0.000, against
                // 22774.8 for the real bed beside it. L sat pinned at the +4 clamp.
                //
                // dbg_gate_fresh says whether the verdict means anything. An unjudged view is not an
                // untrustworthy one: it carries no admissibility objection, so absence stands.
                const bool view_untrustworthy = inst.dbg_gate_fresh and inst.dbg_gated;
                const float raw_free = (observed or view_untrustworthy) ? 0.0f : sil.e_free;
                // P(detect | present, geometry): how confidently the ZED would resolve this bed FROM HERE.
                // in_fov_frac folds the real FRUSTUM + occlusion; range_conf the angular-size drop; central_frac
                // whether the robot is actually LOOKING at it (a peripheral bed clipping the wide FoV edge is
                // NOT a verifying view). A predicted-visible-but-absent observation is only evidence of REMOVAL in
                // proportion to P(detect); the REST is epistemic surprise — "I can't resolve this from here" — which
                // must make the robot GO VERIFY, never delete a bed it never properly looked at.
                // A verifying view = CLOSE (range_conf) + in frustum & unoccluded (in_fov_frac) + the robot is
                // LOOKING at it (central_frac). NOT obliquity: this robot is chronically edge-on and an edge-on
                // bed IS detectable up close (countable_1), so obliquity would wrongly block legitimate removal.
                // ★P(detect) from the shared detector INVERSE model, not a far-range term alone. The old form
                // was monotonic in range, so it had no way to say that standing TOO CLOSE also destroys
                // detectability: at 0.82 m the bed spans fill≈0.80 of the frame and the envelope gives
                // P(detect)=0.035 — a missing mask there is EXPECTED, not evidence the bed is gone. That
                // asymmetry is what let a nose-to-nose approach read as absence. `sil.fill` is measured over all
                // forward-projecting samples including those off-frame, so an overflowing object reads fill>1.
                // Same model the epistemic planner uses to pick the viewpoint — one envelope, both directions.
                const float p_detect = rc::detect::p_detect(sil.fill, sil.in_fov_frac(), det_env_)
                                     * sil.central_frac();
                cycle_p_detect = p_detect;
                const float verify = raw_free * (1.0f - p_detect);        // un-confident absence → go-verify surprise

                // ★p_detect scales the SATURATED delta, not the raw pixel COUNT — ported from door_concept,
                // which documented this before I wrote the count-scaling form here. mask_evidence tanh-saturates
                // the summed log-odds, and with hundreds of silhouette samples the sum sits far past the knee, so
                // multiplying the COUNT by p_detect changes the delta almost not at all until p_detect hits
                // exactly 0. That is why the two long-range deletions happened DESPITE a low p_detect: the 7 m
                // through-a-wall removal ran at p_detect=0.126 and the 6 m one lower still, and both deleted at
                // full strength. The range term was not too weak — it was very nearly INERT over its whole range,
                // biting only at zero. Interpolating between the confirm-only delta and the full delta makes
                // p_detect act linearly end to end, and leaves confirmation (+) untouched.
                const float d_full = rc::exist::mask_evidence(sil.e_occ, raw_free, sil.n_detectable, sm).log_odds_delta;
                rc::exist::Evidence ev_sil;
                ev_sil.e_occ = sil.e_occ; ev_sil.e_free = raw_free; ev_sil.n_reached = sil.n_detectable;
                // ★INTERPOLATE FROM ZERO, NOT FROM THE OCCUPANCY-ONLY FLOOR. The old form was
                //     delta = d_conf + p_detect * (d_full - d_conf)
                // where d_conf was mask_evidence(e_occ, free=0, …) — the CONFIRM-ONLY delta. Its comment
                // claimed "p_detect -> 0 => pure HOLD"; it does not, because it leaves +d_conf standing, and
                // an occupancy-only likelihood is always positive. (d_conf is no longer computed at all — it
                // survived the fix as an unused variable, which is how the compiler kept pointing at the
                // deleted ratchet long after it stopped firing.) That is precisely the
                // RATCHET this header warns about — "an occupancy-only channel is not a likelihood ratio,
                // it can only push L to +L_max, where it sticks forever" — and it is what it did again:
                // a phantom bed standing INSIDE the dining set collected occupancy from the real
                // table and chairs in its volume, sat at L = +4.00 with lfree = 483 against locc = 206, and
                // could not be removed while the robot stared straight at it.
                //
                // A probe that could not have resolved the object is not evidence EITHER WAY, so the honest
                // update is 0. Scaling the full likelihood ratio by p_detect gives exactly that, keeps the
                // update SYMMETRIC as this file requires, and still reproduces the old behaviour at
                // p_detect -> 1 where the two forms coincide.
                // ★★★A DETECTION IS SELF-CERTIFYING — the model may price a MISS, never a HIT.
                // p_detect answers "could this look have resolved the object". When a mask of this label
                // actually arrived, that question is settled BY THE OBSERVATION, and `raw_free` is already
                // 0 on such a cycle (see above), so the delta here is pure occupancy from a real detection.
                // Scaling it by a PREDICTED p_detect then throws away a confirmation the detector just
                // made, and at p_detect≈0 throws away all of it — the camera can neither refute nor DEFEND,
                // leaving the LiDAR carve to decide alone. That is what killed hood_1 (ex_p 0.959 -> 0.053
                // with ex_socc = 0.0 and ex_pdetect = 0.000 on every cycle of the decay).
                // ★MEASURED 2026-08-17, and this is why it is not a tuning question: calibrating p_detect
                // against the observed fire rate over 13 316 in-view rows, the bin the model calls
                // [0.0,0.1) — 38% of all cycles — actually fires **35.3%** of the time. The model is
                // silencing a channel that is working.
                // ★NO RATCHET. The one this file warns about came from letting an OCCUPANCY-ONLY delta
                // stand at p_detect→0 on cycles with no detection at all — a phantom hood accreting LiDAR
                // returns from the real table inside its volume. This is the opposite case and cannot do
                // that: `observed` requires a fresh mask OF THIS LABEL, which a phantom by definition does
                // not get. False positives are already priced by clutter_prob inside the likelihood ratio,
                // which is where that risk belongs — not in a geometric visibility term.
                const float p_confirm = observed ? 1.0f : p_detect;
                ev_sil.log_odds_delta = p_confirm * d_full;
                inst.dbg_ex_sil_free_eff = raw_free * p_detect;   // diagnostic: absence mass actually admitted
                inst.dbg_ex_pdetect = p_detect; inst.dbg_ex_central = sil.central_frac();
                // p_detect passed EXPLICITLY: log_odds_delta already carries it, but the second argument is
                // also what the frame-correlation weighting reads (rho_eff = rho*(1-p_detect)). Defaulting it
                // to 1.0 tells the belief every miss was a maximally unambiguous look, so correlated misses
                // count as independent. Inert while ExistenceFrameCorrelation is 0; wrong once it is measured.
                inst.ex_mask_looks.add(mask_stamp_ms, scene_, cfg_.look_acf);   // ET1: the mask channel's look (raw stamp)
                mask_look_eff = inst.ex_mask_looks.span;
                inst.existence.set_look_span(inst.ex_mask_looks.span);
                inst.existence.integrate(ev_sil, p_confirm);
                inst.occ_delta_cycle += inst.existence.last_increment();
                integrated = true;
                // Route the un-resolvable absence into an epistemic VERIFY pull (decayed accumulator). When it
                // builds up, the bed is flagged for verification (the epistemic planner drives the robot to a
                // good ZED viewpoint). Removal then only ever fires from a HIGH-p_detect view — verification-gated.
                const float vss = cfg_.verify_surprise_smooth;
                inst.verify_surprise = (1.0f - vss) * inst.verify_surprise + vss * verify;
                inst.wants_verification = inst.verify_surprise > cfg_.existence_verify_surprise;
            }
        }

        // ── CONTOUR channel (classifier-free) — RGB/DEPTH clock ─────────────────────────────────────────
        // ★THIS IS THE ONLY CHANNEL THAT STILL CARRIES INFORMATION WHEN THE DETECTOR GOES BLIND, which is
        // the failure that deletes objects that are plainly there. Every other channel above ends at a
        // classifier: the silhouette channel asks whether YOLO painted "bed" on these pixels, and
        // when the robot closes in and the network's label collapses, "no mask here" is charged as ABSENCE
        // of the bed rather than absence of the label. Measured on door_concept 2026-09-09, P(door) over
        // a plainly visible door fell 0.995 → 0.138 → 0.048 on approach while the network called it `wall`
        // at 0.676 — confident absence at exactly the range where the object filled the frame.
        //
        // Two questions, no network in either:
        //   RGB   — is there an intensity boundary along the projected face, more than there is along the
        //           same face slid sideways along the wall? A relative statistic, because gradient has no
        //           absolute scale, so it NEEDS the null and stays silent without one.
        //   DEPTH — is there a surface at the distance the belief predicts, with space behind its edge?
        //           An absolute statistic, because metres are metres. It needs no null, and it is the half
        //           that can say "we are looking straight through where the bed is supposed to be".
        // Both are bounded and dimensionless, so they SUM, and the sum passes through one tanh — which is
        // the common-mode treatment they need, being two consequences of the same fact.
        if (cfg_.contour_check_enabled and frames_fresh_
            and ((rgb_frame_ != nullptr and not rgb_frame_->empty())
                 or (depth_frame_ != nullptr and not depth_frame_->empty())))
        {
            const int fc = (rgb_frame_ != nullptr and not rgb_frame_->empty()) ? rgb_frame_->cols
                         : (depth_frame_ != nullptr ? depth_frame_->cols : 0);
            const int fr = (rgb_frame_ != nullptr and not rgb_frame_->empty()) ? rgb_frame_->rows
                         : (depth_frame_ != nullptr ? depth_frame_->rows : 0);
            const auto t_ct = rc::sub_stage(&rc::TickTiming::ex_contour);   // [timing] contour channel (RT + edge/depth)
            const auto cs = fitter.compute_contour_set(inst, frame_stamp_ms_, fc, fr);
            float verdict = 0.0f;
            int   n_used  = 0;

            if (cs.face.valid() and rgb_frame_ != nullptr and not rgb_frame_->empty())
            {
                std::vector<std::vector<cv::Point>> ctl;
                ctl.reserve(cs.controls.size());
                for (const auto& c : cs.controls)
                    ctl.push_back(c.px);
                const auto es = rc::edges::contour_edge_support(*rgb_frame_, cs.face.px, ctl);
                // ★THE GATE IS HERE, NOT INSIDE contour_evidence, because it is THIS channel's own
                // precondition: with no surviving control the RGB statistic has no scale and means
                // nothing. `excess` and not `support` — the ratio form discards magnitude, and a
                // near-blank region then produces a confident-looking refutation out of no measurement
                // at all (it deleted a live door that way on 2026-09-09).
                if (es.n_samples > 0 and es.n_controls > 0)
                {
                    verdict += es.excess;
                    n_used   = std::max(n_used, es.n_samples);
                    inst.dbg_ex_edge_excess = es.excess;
                    inst.dbg_ex_edge_n      = es.n_samples;
                }
            }
            if (cs.face.valid() and depth_frame_ != nullptr and not depth_frame_->empty())
            {
                rc::edges::ContourDepthParams dp;
                // σ_d from the belief's OWN position uncertainty, not a constant: a bed whose centre is
                // poorly known must not be judged against its predicted depth as if it were pinned. The
                // relative term is the stereo camera's, whose error grows with range.
                const auto& P = inst.ai2_belief.covariance();
                dp.sigma_depth_m = std::sqrt(std::max(1e-4f, static_cast<float>(P(0, 0) + P(1, 1))));
                dp.depth_scale_x = (fc > 0) ? static_cast<float>(depth_frame_->cols) / fc : 1.0f;
                dp.depth_scale_y = (fr > 0) ? static_cast<float>(depth_frame_->rows) / fr : 1.0f;
                const auto ds = rc::edges::contour_depth_support(*depth_frame_, cs.face, cs.controls, dp);
                if (ds.n_samples > 0)
                {
                    verdict += ds.verdict;
                    n_used   = std::max(n_used, ds.n_samples);
                    inst.dbg_ex_depth_verdict = ds.verdict;
                    inst.dbg_ex_depth_bias_m  = ds.mean_bias_m;
                    inst.dbg_ex_depth_n       = ds.n_samples;
                }
            }

            // n_used == 0 ⇒ nothing was measured ⇒ contour_evidence HOLDs. Not measured and refuted must
            // not look alike to the belief, which is the mistake that deleted a door in plain view.
            const rc::exist::Evidence ev_c = rc::exist::contour_evidence(verdict, n_used, sm);
            inst.dbg_ex_contour_dL = ev_c.log_odds_delta;
            if (ev_c.n_reached > 0)
            {
                inst.existence.set_look_span(inst.ex_rgb_looks.add(frame_stamp_ms_, scene_, cfg_.rgb_look_acf));   // ET1/FX1: the RGB channel
                inst.existence.integrate(ev_c, 1.0f);
                inst.occ_delta_cycle += inst.existence.last_increment();
                integrated = true;
            }
        }

        // LiDAR occupancy carve of the WHOLE SOLID BOX z∈[0, H] — LiDAR clock. A bed is one solid
        // floor-anchored cuboid (countable_model.cpp), so every ring that reaches it strikes real surface at
        // whatever height it happens to sweep: a return inside the volume is occupancy, a beam through it is a
        // pass-through. The table-concept original carved only the [H−3cm, H] top slab plus four 2.5 cm corner
        // "leg" columns — a 3 cm sliver at 1.9 m that the horizontal rings almost never intersect, so the bed's
        // massively-hit solid body contributed NO confirmation and ex_locc swung erratically between 0.03 and 70
        // depending on whether a ring happened to graze a fake leg. See [[bed-table-geometry-churn]].
        // Both LiDARs are carved: the low bpearl strikes the bed body low, the high helios mid/upper.
        // With Model.ExistenceCarveParts the carve uses the class's composed parts (carve_parts) instead of this one solid box.
        if (sweep)
        {
            const auto t_lc = rc::sub_stage(&rc::TickTiming::ex_lidar_carve);   // [timing] LiDAR carve channel
            inst.dbg_ex_lidar_sweep_ms = sweep_stamp_ms; inst.dbg_ex_lidar_dL = 0.0f; inst.dbg_ex_lidar_interior = 0.0f;   // FX1 log
            // Model.ExistenceCarveParts: carve the class's composed parts (headboard, legs, tank, …) instead of the
            // one solid fitted box. The parts depend on this cycle's fitted state, so they are laid out per instance.
            std::vector<rc::exist::BoxPart> carve_parts;
            if (cfg_.existence_carve_parts)   // the belief's own parts table at its current proportions (K2a, K2a-L): one geometry
                carve_parts = rc::ai::parts::carve_parts(bs.w, bs.h, bs.H, inst.ai2_belief.parts_table(), span.z0(bs.H));
            rc::exist::Evidence ev = cfg_.existence_carve_parts
                ? rc::exist::carve_parts(origin, *sweep, bs.cx, bs.cy, bs.yaw, carve_parts, surf_sigma, sm)
                : rc::exist::carve_box(origin, *sweep, bs.cx, bs.cy, bs.yaw, bs.w, bs.h,
                                       span.z0(bs.H), bs.H, surf_sigma, sm);
            if (sweep_bp != nullptr)   // second ray-set, own origin (occlusion-aware first-hit) — occupancy only
            {
                const rc::exist::Evidence bp = cfg_.existence_carve_parts
                    ? rc::exist::carve_parts(origin_bp, *sweep_bp, bs.cx, bs.cy, bs.yaw, carve_parts, surf_sigma, sm)
                    : rc::exist::carve_box(origin_bp, *sweep_bp, bs.cx, bs.cy, bs.yaw,
                                           bs.w, bs.h, span.z0(bs.H), bs.H, surf_sigma, sm);
                ev.e_occ += bp.e_occ; ev.n_reached += bp.n_reached;
            }
            // ★MUTUAL EXCLUSION (SHARED, common/exclusion). Returns coming from a volume a SENIOR object
            // already explains are not evidence that THIS object exists. Without it, countable_2 — created
            // on top of door_3, 16 cm apart, same width, same yaw — was confirmed by the door's returns on
            // 100% of 4122 cycles (occ 316 vs free 13), which re-pinned L at its +4 clamp and made removal
            // structurally impossible. Continuous: the occupancy is scaled by how much of us the senior
            // covers, so an object that merely ABUTS a neighbour (the kitchen run) is untouched.
            if (claims_)
            {
                const auto& bs0 = inst.ai2_belief.state();
                // The body's band, [0, H] for a bed on the floor, [H − e, H] for a hood — which is what keeps a hood
                // directly above a worktop (or a cabinet below a hood) from reading as a claim on its volume.
                // OF1 review I1: a RESTING body is weighed over its support responsibilities (the last staging's r), each
                // hypothesis k excluding k's own claim and standing the body on k's top — the cup's table does not explain the cup.
                // Every other class (and a resting one not yet staged) keeps the plain band test, bit for bit.
                const rc::geom::Footprint fp0{bs0.cx, bs0.cy, bs0.w, bs0.h, bs0.yaw};
                float w_excl = 1.0f;
                if (span.rests_on() and not inst.support_r.r.empty())
                {
                    std::vector<rc::countable::support::Candidate> local;
                    rc::countable::support::RoomArea area;
                    const auto cands = fitter.weighing_candidates(local, area);
                    w_excl = inst.exclusion.occupancy_weight(
                        rc::countable::support::support_hypotheses(fp0, *claims_, cands, inst.support_r, 0.0f, bs0.H - span.base_m));
                }
                else
                    w_excl = inst.exclusion.occupancy_weight(fp0, *claims_, span.z0(bs0.H), bs0.H);
                if (w_excl < 1.0f)
                {
                    ev.e_occ *= w_excl;
                    if (fitter.should_log(inst))
                        std::print("[{}] [exclusion] occupancy x{:.2f} — '{}' already claims {:.0f}% of this volume\n",
                                   inst.node_name, w_excl, inst.exclusion.senior_node,
                                   100.0f * inst.exclusion.claimed);
                }
            }
            inst.dbg_ex_lidar_occ = ev.e_occ; inst.dbg_ex_lidar_free = ev.e_free; inst.dbg_ex_lidar_n = ev.n_reached;
            inst.dbg_ex_lidar_interior = ev.e_interior;   // FX1: before the observed-guard below zeroes it
            if (ev.n_reached > 0)                                                    // 0 ⇒ not probed ⇒ HOLD
            {
                // ── P(detect) for the LiDAR, exactly as the silhouette has one ────────────────────────
                // Absence is evidence of removal only in proportion to how well this sensor could have
                // resolved the object FROM HERE. The camera has had that discipline all along (range_conf x
                // in_fov_frac x central_frac); the LiDAR did not, and once solid_delta made this channel
                // SYMMETRIC that omission became a deletion mechanism: LiDAR is 360°, so it votes every cycle
                // regardless of where the robot is looking. A bed was removed with the robot 6 m away and
                // FACING AWAY — the camera correctly HELD (n_detectable==0, nothing integrated) while the
                // LiDAR walked L down on its own. See [[existence-policy-unification]].
                //
                //   coverage = n_reached / LidarCoverageN0 — how many beams actually reached the footprint
                //              against the count that constitutes a resolving look. That constant already
                //              exists and already means exactly this (the fit uses it the same way), so this
                //              introduces no new number. At 6 m the rings are sparse, a handful of beams
                //              graze the box, coverage ~0 ⇒ absence says nothing ⇒ HOLD. Up close a phantom
                //              is swept by many beams, coverage 1 ⇒ absence at full strength ⇒ it still dies.
                //
                // ★Applied to e_interior AS WELL as e_free. Only e_free was degraded before, so the interior
                // term — the one that makes a phantom-over-a-wall die — went in at FULL strength from any
                // distance. That was a plain bug, not a policy choice.
                const float lidar_range = (origin - Eigen::Vector3f(bs.cx, bs.cy, span.zc(bs.H))).norm();
                const float coverage = (cfg_.lidar_coverage_n0 > 0.0f)
                                     ? std::min(1.0f, static_cast<float>(ev.n_reached) / cfg_.lidar_coverage_n0)
                                     : 1.0f;
                // ★Same admissibility rule as the silhouette: a frame that may not MOVE the geometry may not
                // DESTROY the object. I applied this to the camera channel first and the bed died in exactly
                // the same 5 seconds, because the LiDAR half had no such gate — etc/ai2_log.csv 20:08 shows
                // ex_sfree_eff = 0 on every row (camera correctly silent) while ex_lfree_eff ran 714 → 971 with
                // ex_locc ≈ 0.017: ~900 beams passing straight THROUGH the believed box each cycle.
                //
                // Both sensors were saying the same true thing — the believed box is not where the bed is —
                // and neither was entitled to act on it. The belief froze at cycle 16 (motion gate) while the
                // robot drove 2.3 m → 1.15 m; a stale box at 1 m is metres of ray error and a whole frame of
                // pixel error. The evidence is about OUR registration, not about the bed's existence.
                // Occupancy is unaffected: a return that lands on the box can only ever confirm.
                // Same freshness rule as the silhouette guard above: a verdict from a cycle that had no
                // mask is stale, and a stale objection must not silence the LiDAR's absence either.
                const float admissible = (inst.dbg_gate_fresh and inst.dbg_gated) ? 0.0f : 1.0f;
                const float p_detect_lidar = absence_range_conf(lidar_range) * coverage * admissible;
                // A bed IS a faithful opaque solid, so it declares itself as one and gets the symmetric
                // policy: a return at the near face is FOR; a through-beam and — the fix — a return metres deep
                // INSIDE the volume are AGAINST, because a solid bed would have blocked them.
                //
                // This replaces occupancy-only, which was a RATCHET: it could only push L to the +4 clamp, and
                // being integrated after the silhouette it re-pinned L there every cycle, before should_remove
                // ran. Live: phantom countable_2 accrued confident camera absence on 2885 of 3255 cycles
                // (~5 min, mean sfree_eff 85.5) and its ex_L NEVER went below its initial 0.00, streak never
                // left 0 — immortal. The wall behind it supplied ~54 interior returns/cycle that the old code
                // scored as proof it existed. See [[existence-policy-unification]].
                // Same interpolation as the silhouette above: scale the SATURATED delta, not the raw beam
                // counts. solid_delta tanh-saturates too, and with ~900 beams the sum is far past the knee, so
                // multiplying e_free/e_interior by p_detect barely moved the result — exactly the inertness
                // door_concept documented for the mask channel.
                // (The occupancy-only counterpart — solid_delta on an Evidence with e_free/e_interior
                //  zeroed — is deliberately NOT computed: interpolating from it is the ratchet above.)
                // ★★AND A CHANNEL MAY NOT VOTE ABSENCE ON AN OBJECT ANOTHER SENSOR IS HOLDING THIS FRAME.
                // `admissible` above asks whether OUR REGISTRATION is trustworthy; this asks a different
                // question — did something else already answer it. The silhouette channel has had this rule
                // for months ("if the object was DETECTED by any sensor this frame it is not gone, so
                // suppress ABSENCE; occupancy always counts") and the LiDAR carve never got it, which is an
                // omission rather than a difference. A through-beam grazing the volume and a YOLO mask
                // sitting on the object are not two opinions to average: one resolved it, the other did not.
                //
                // MEASURED across this family on 2026-08-11: hood voted free > occupancy on 84% of probed
                // cycles (mean 15.1 occ vs 18.7 free) while the ZED delivered ~1800 mask points every frame
                // and the silhouette channel's admitted absence summed to EXACTLY ZERO over 50 983 rows —
                // camera confirming, LiDAR vacating, LiDAR winning, 18 deaths in one 1.5 h run. bottle showed
                // the same shape (2.5x, YOLO holding it on 72% of them). Occupancy is untouched: a return
                // from inside the volume can only ever confirm.
                if (observed)
                {
                    ev.e_free = 0.0f;
                    ev.e_interior = 0.0f;
                }
                const float l_full = rc::exist::solid_delta(ev, sm);        // occupancy + absence
                inst.dbg_ex_lidar_free_eff = (ev.e_free + ev.e_interior) * p_detect_lidar;
                // Same correction as the silhouette channel above: interpolate from ZERO.
                ev.log_odds_delta = p_detect_lidar * l_full;
                inst.dbg_ex_lidar_dL = ev.log_odds_delta;   // FX1: the channel's own verdict, logged (its sign is the event)
                inst.existence.set_look_span(inst.ex_lidar_looks.add(sweep_stamp_ms, scene_, cfg_.lidar_look_acf));   // ET1/FX1: LiDAR's
                inst.existence.integrate(ev, p_detect_lidar);   // see the note at the silhouette integrate
                inst.occ_delta_cycle += inst.existence.last_increment();
                integrated = true;
            }
        }

        // ★DEBOUNCE ON LOOKS, NOT CYCLES. `++` also counted the cycles where p_detect was 0 and the
        // channel had just, correctly, HELD — so an instance that dipped below the boundary once was
        // deleted RemoveFrames cycles later regardless of what happened in between. Measured in
        // door_concept, where 12 of 12 deaths had fixated=0: the `if (integrated)` guard does NOT
        // prevent this, because a channel that ran and resolved nothing still sets integrated.
        // Accumulating p_detect makes RemoveFrames a number of IDEAL observations (table/bottle unit).
        //
        // ★AND IT IS DECIDED EVERY CYCLE, NOT ONLY ON AN EVIDENCE CYCLE. The `if (integrated)` guard used
        // to wrap this call, which is what made a stalled debounce SILENT: on a cycle where no channel ran the
        // streak neither advanced nor reset, and the same guard suppressed the per-cycle log row, so the frozen
        // state left no trace at all. Measured on table_concept (2026-08-11): a condemned phantom sat at
        // p(exists)=0.055 with streak 1.53/15 and stopped logging 7 300 cycles before the run ended. The
        // arithmetic here is unchanged — a non-resolving cycle adds 0, and a belief above the boundary is
        // already reset — what changes is that the stall becomes observable, and that `required` now falls
        // with confidence (see rc::exist::required_observations).
        const auto t_dec = rc::sub_stage(&rc::TickTiming::ex_decide);   // [timing] removal decision + per-cycle log (to end of body)
        const auto verdict = rc::exist::decide_removal(
                inst.existence, inst.existence_debounce, policy, cycle_p_detect, mask_look_eff);   // the silhouette's look (its p_detect)
        doomed_now = verdict.remove;
        if (verdict.stalled)
            std::print("{}: {}\n", cfg_.agent_name, rc::exist::stall_note(inst.node_name, inst.existence,
                                                                     inst.existence_debounce, verdict));

        // ★AND THE MIRROR CASE, structurally unreportable until 2026-08-15: NOT condemned, and nothing
        // has resolved it for a long time. `stalled` is computed AFTER decide_removal's not-condemned
        // early return, so a belief pinned at the +4 clamp by evidence no look can contradict said
        // NOTHING — a phantom bed held there by a DOOR's returns sat silent for an hour with
        // streak 0 on all 9714 rows. A REPORT only; nothing branches on it.
        if (verdict.unfalsifiable)
            std::print("{}: {}\n", cfg_.agent_name,
                       rc::exist::unfalsifiable_note(inst.node_name, inst.existence, verdict));

        // The per-cycle READOUT still belongs to an evidence cycle: a cycle in which nothing was measured has
        // nothing new to report about the evidence, only about the decision (printed above when it stalls).
        if (integrated)
        {
            if (fitter.should_log(inst))
                std::print("[{}] [existence] L={:.2f} p={:.2f} | lidar occ={:.1f} free={:.1f} n={} | sil occ={:.0f} free={:.0f} ndet={} | {} streak={:.1f}/{:.1f}\n",
                           inst.node_name, inst.existence.logodds(), inst.existence.p_exists(),
                           inst.dbg_ex_lidar_occ, inst.dbg_ex_lidar_free, inst.dbg_ex_lidar_n,
                           inst.dbg_ex_sil_occ, inst.dbg_ex_sil_free, inst.dbg_ex_sil_ndet,
                           observed ? "obs" : "-", inst.existence_debounce.streak, verdict.required);

            // Persist the existence trajectory across the OUT-OF-FoV stretch that a fit row can't reach: an
            // out-of-view instance is not fit (no fresh mask) so no ai2_log row is written for it — yet this is
            // exactly where a spurious LiDAR-absence carve accrues and removes a real bed. Emit a row here for
            // non-observed instances only (observed ones already got a fit row this cycle → no double-log).
            if (not observed)
                fitter.log_existence_cycle(inst);
        }
        if (doomed_now)
            doomed.push_back(id);
    }
    ev_g.removals     += static_cast<int>(doomed.size());   // EvidenceMonitor counters
    ev_g.removals_cum += static_cast<long>(doomed.size());
    for (const std::uint64_t id : doomed)
    {
        const auto t_rm = rc::sub_stage(&rc::TickTiming::ex_removal);   // [timing] removal + graph delete
        std::print("{}: [existence] removing {} id={} — free-space evidence (empty volume)\n", cfg_.agent_name, cfg_.concept_class, id);
        if (auto it = fitter.instances().find(id); it != fitter.instances().end())
        {
            // Record BEFORE teardown, while the existence state that justified the kill is readable.
            if (on_remove) on_remove(id, it->second);
            it->second.affordance.remove();
            it->second.approach.remove();   // K2b: its approach node goes with it
        }
        fitter.forget_node(id);
        G_->delete_node(id);
    }
}

}  // namespace rc
