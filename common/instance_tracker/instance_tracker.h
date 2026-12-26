/*
 * instance_tracker.h
 *
 * Shared multi-object BIRTH / ASSOCIATE / DEATH layer for the CORTEX concept agents
 * (table_concept, bottle_concept, …). It turns the per-cycle set of detections (mask slices of the
 * agent's label) + the current set of tracks (the agent's live instances) into:
 *   - an ASSOCIATION  (which detection feeds which instance) — gated, global 1-to-1, not greedy,
 *   - a list of BIRTHS (detections unexplained by any instance for a sustained run → spawn a new one),
 *   - a list of DEATHS (instances unsupported for too long → retire).
 *
 * Object-AGNOSTIC: it reasons only about 2-D centres + (optional) XY covariances. The agent fills a
 * TrackView per instance (centre from the fit, cov from the stabiliser posterior / P) and a
 * DetectionView per mask slice, calls update() once per cycle, and acts on the result (delete dead
 * nodes, scaffold born ones from the detection, set inst.assigned_mask so observe() uses the RIGHT
 * mask instead of a greedy nearest-neighbour). Header-only; depends only on Eigen.
 *
 * Association = covariance-gated cost (squared Mahalanobis when the track has a cov, else squared XY
 * distance vs a metric gate), solved by greedy-lowest-cost over gated pairs — exact 1-to-1 for the
 * small instance counts these agents see, without a full Hungarian. The create-vs-assign decision is
 * the model-selection the agent already uses for the support surface, lifted to instances: a detection
 * that NO instance explains (outside every gate), held birth_frames consecutive frames and far enough
 * from every track, is better explained by a NEW object than by stretching an existing fit.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <map>
#include <vector>

#include "../capture_clock/capture_clock.h"   // rc::capture::LookAcf / LookHistory (ET1)
#include "shape_gate.h"                       // rc::assoc — size/height-aware association (spec 2026-12-14 rev 1)
#include <optional>
#include <span>
#include <Eigen/Dense>

namespace rc {

struct TrackView;
struct DetectionView;

// Tunables for the birth/associate/death policy (gates, costs, birth/death debounce). Physical, not tuned.
struct TrackerParams
{
    float gate_mahalanobis = 9.0f;    // χ²₂ gate (~3σ) for a det↔track match when the track has a cov
    float gate_fallback_m  = 0.40f;   // metric XY gate (m) when the track has no usable cov yet
    // Detection-noise std R (m) added to the track cov P to form the INNOVATION covariance S = P + R²I
    // used by the Mahalanobis gate. Without it the gate uses P alone, so an overconfident fit (σ ~mm)
    // rejects every real detection (the raw mask centroid wanders cm-scale vs the de-projected fit
    // centre) → tracks starve and die. R is the measurement spread: centroid jitter + centroid-vs-axis
    // offset. Must be ≥ that offset; default covers a ~6 cm front-arc/de-projection gap.
    float detection_noise_m = 0.05f;
    // ★A COUNT OF IDEAL OBSERVATIONS, and therefore a REAL number — not a frame count. `streak`
    // accumulates fractional birth_evidence (confidence x detectability), so an integer threshold could
    // only ever express whole ideal observations while the thing it is compared against moves in
    // fractions. It became a real constraint on 2026-09-09: grading the semantic model changed mask
    // confidence from a constant 1.000 to a median 0.826, and the rescaled threshold (8 x 0.826 = 6.6)
    // was not expressible. Widening is behaviour-preserving for every agent that passes a whole number.
    float birth_frames     = 5.0f;    // ideal observations a detection must accumulate to spawn a track
    int   death_frames     = 60;      // consecutive frames a track may go unsupported before retirement
    float birth_min_sep_m  = 0.25f;   // a birth candidate must be ≥ this from every existing track AND from
                                      // every other pending candidate (anti-duplicate)
    float birth_match_m    = 0.20f;   // a pending candidate persists across frames if a fresh unassigned det
                                      // lands within this of it
    // Multi-detection fusion: when true, ONE track may absorb SEVERAL detections in a cycle (each detection
    // still goes to at most one track). Use it when the same object is seen by independent sensors in the same
    // frame (e.g. a table in both the ZED and the ricoh-360 masks) and the agent wants to fuse ALL of them —
    // it runs one belief update per assigned slice, so each sensor keeps its own R and common-mode error.
    // false (default) = classic 1-to-1 (a track takes only its single best detection). bottle/chair unchanged.
    bool  multi_det_per_track = false;
    // Assignment COST for cov-bearing pairs (the GATE is always squared Mahalanobis ≤ gate_mahalanobis).
    // false → cost = m² (raw squared Mahalanobis). true → cost = ½(m² + ln|S|), the Gaussian negative
    // log-likelihood (additive constant dropped, argmin-invariant). The ln|S| term makes tracks with
    // DIFFERENT cov sizes compete by likelihood, not raw distance — a wide freshly-born track no longer
    // out-bids a tight mature one merely by being nearer. Note: NLL costs (cov pairs) are on a different
    // scale than the metric-fallback r² (no-cov pairs); when both kinds coexist in one frame the cov
    // pairs sort first — usually desirable (an established track wins), but be aware when enabling.
    bool  nll_cost = false;
    // Optional VERTICAL separation gate (m). 0 (default) = disabled → purely 2-D association (bottle/
    // chair/table unchanged). When > 0, a det↔track pair is infeasible if |det.z − track.z| exceeds it,
    // and a detection stacked vertically above/below a track (beyond this) does NOT count as "on top of"
    // it for the birth-separation test. cabinet_concept uses it so a WALL-unit mask (z≈1.7) and a BASE
    // run (z≈0.35) sharing an XY footprint become DIFFERENT tracks instead of one flip-flopping instance.
    float z_gate_m = 0.0f;
    // ET1 fix rounds 2-3 (countable_concept; PMB reads the same primitive): the detector's MEASURED autocorrelation by scene time and
    // the agent's scene time. When both are set, a candidate keeps its own looks per sensor (rc::capture::LookHistory) and a detection
    // carrying its RAW capture stamp accrues birth_evidence × the look's worth in NOMINAL looks (LookHistory::span, the N_nom inverse of
    // its N_eff): at unit evidence, streak ≥ birth_frames ⇔ N_eff ≥ LookAcf::n_nom(birth_frames). Unknown scene time ⇒ the look adds
    // nothing.
    // nullptr (default, every other agent) ⇒ birth_evidence per detection, exactly as before.
    const rc::capture::LookAcf*   look_acf = nullptr;
    const rc::capture::SceneTime* scene    = nullptr;
    // SHAPE GATE (spec 2026-12-14 rev 1, bed fault c; shape_gate.h): when on, a cov-bearing pair whose track carries a ShapeEnvelope
    // and whose detection carries its points is scored on T = m²_centre + the one-sided excess of its points beyond the believed
    // solid + the self-body term, gated at the CENTRE gate's tail probability (rc::assoc::joint_gate). shape_edge_var = the
    // detector's boundary error variance (m²). false (default, every other agent) ⇒ the centre gate alone, bit for bit.
    bool  shape_gate = false;
    float shape_edge_var = 0.0f;
    // EXPLAIN BEFORE BIRTH (spec 2026-12-26 one-question-same-object §4.1): P(detection d and track t are ONE object), the agent's merge
    // model's answer. Asked only of a detection every gate left unassigned, over the tracks the z gate does not reject; the track with
    // the largest P (NaN ignored) EXPLAINS the detection when that P > 1/2 (the MAP boundary of a two-hypothesis posterior): it is assigned
    // (or, when the track is already used and multi_det_per_track is off, only marked explained), so the node is charged no miss and the
    // detection never reaches the birth step. Empty (default, every other agent) ⇒ no step, bit for bit.
    std::function<double(int det, const TrackView&, std::span<const DetectionView> dets)> one_object;
};

// One live instance the tracker reasons about (filled by the agent from its instances each cycle).
struct TrackView
{
    std::uint64_t   id  = 0;
    Eigen::Vector2f xy  = Eigen::Vector2f::Zero();   // current/predicted centre (room frame)
    Eigen::Matrix2f cov = Eigen::Matrix2f::Identity();
    bool            has_cov = false;                 // false → use the metric fallback gate
    float           z   = 0.0f;                      // vertical coord for the optional z_gate (see TrackerParams)
    // Negative-information gate for DEATH: only accrue an unsupported "miss" when the object SHOULD be
    // visible (inside the camera frustum, not behind it) yet wasn't detected — that is real evidence it
    // was removed. Out-of-FoV absence is NOT evidence: with expected_visible=false the miss timer is
    // HELD, so the instance persists. Default true = legacy (every unsupported frame counts).
    bool            expected_visible = true;
    std::optional<rc::assoc::ShapeEnvelope> shape;   // the believed solid (TrackerParams::shape_gate); absent ⇒ the centre gate
};

// Where a track would put THIS detection: the predicted detection position (room XY) and the covariance that prediction adds to
// the innovation (beyond the track's P and the detection noise). A mask's centroid is the centroid of the part of the object the
// view shows, not the object's centre: for a 1.9 m sofa cut by the image border they differ by up to 0.9 m (spec Fable verdict
// 12-20 §2.1, "Detection"). The agent computes it (it owns the camera and the renderer); the tracker only uses it.
struct PredictedDetection
{
    Eigen::Vector2f xy  = Eigen::Vector2f::Zero();
    Eigen::Matrix2f cov = Eigen::Matrix2f::Zero();
};

// One incoming detection (the agent's mask slice). slice_index maps the assignment back to the packet.
struct DetectionView
{
    Eigen::Vector2f xy = Eigen::Vector2f::Zero();
    int             slice_index = -1;
    float           z  = 0.0f;                       // vertical coord for the optional z_gate (see TrackerParams)
    // A detection may ASSOCIATE to (refine) an existing track regardless, but only a birthable one may
    // SPAWN a new instance. The agent sets this false for evidence it judges too weak to create an object on
    // its own this frame — e.g. a low-confidence or high-range-variance 360-RGB/LiDAR peripheral mask. Such a
    // detection still refines a track it gates to; it just can't birth phantoms. Default true.
    bool            birthable = true;
    int             support   = 0;        // support-point count of this detection; 0 = not supplied.
                                          // Lets an agent compare masks WITHIN a frame (same range,
                                          // so no normalisation) to tell a fragment from an object.
    // Per-frame BIRTH EVIDENCE this detection contributes to its pending candidate's maturation. Default 1.0 ⇒
    // the classic "birth_frames consecutive frames" behaviour (streak += 1 each frame). An agent that has an
    // INDEPENDENT corroborating cue this frame (e.g. table_concept: residual-grid surprise mass under the
    // detection — the geometry already agrees a real object is here) raises it >1 so a corroborated detection
    // crosses the birth boundary in fewer frames, while an un-corroborated/phantom detection (evidence 1.0)
    // still serves the full debounce. Birth becomes evidence-accumulation-to-a-boundary, not a fixed counter.
    float           birth_evidence = 1.0f;
    // This detection's own position variance (m², isotropic) — the per-SOURCE measurement covariance. < 0 (default) ⇒ the
    // classic behaviour: the gate uses detection_noise_m² and a pending candidate is matched by birth_match_m. ≥ 0 ⇒ the gate
    // uses THIS variance, and candidates are matched by Mahalanobis distance over their summed variances (3σ = gate_mahalanobis),
    // so evidence from two sensors for one object accrues to ONE candidate (e.g. a ZED centroid and a noisier 360° one).
    float           xy_var = -1.0f;
    int             sensor = 0;           // which sensor produced it; evidence from DIFFERENT sensors merges in one frame, the same sensor's duplicates do not
    std::uint64_t   wall_ms = 0;          // ET1: the detection's RAW capture stamp (0 = unstamped: birth_evidence as is); see look_acf
    float           dbg_size_w = 1.0f;   // diagnostic passenger: a candidate observation weight that
                                        // is NOT applied, carried so the agent can log it beside the det
    // SHAPE GATE (TrackerParams::shape_gate): the detection's support points (room frame; the caller keeps them alive through
    // update()) and its world fraction (self-body, 1 = every point the world's). nullptr ⇒ the centre gate.
    const std::vector<Eigen::Vector3f>* pts = nullptr;
    float           world_fraction = 1.0f;
    // VISIBLE-PART ASSOCIATION (step 3d): given a track (with a covariance), where it predicts this detection. Empty, or nullopt for
    // a track ⇒ the track's centre, exactly as before. Births and candidates still use xy (a detection's own position).
    std::function<std::optional<PredictedDetection>(const TrackView&)> predict;
};

// One cycle's decision: det→track assignment + which detections birth + which tracks die.
struct TrackerResult
{
    std::vector<int>           assignment;   // per detection: index into `tracks` (-1 = unassigned)
    std::vector<int>           births;       // detection indices that should spawn a new instance
    std::vector<std::uint64_t> deaths;       // track ids to retire

    // ── Candidate identity: lets an agent ACCUMULATE the probation burst (common/birth_fragment) ──
    // A pending candidate matures over birth_frames observations, but the tracker only ever kept a
    // streak counter and the LATEST xy — every mask cloud seen while maturing was discarded, so an
    // instance was born from ONE frame's centroid despite several frames of evidence having been
    // examined. Exposing a stable id per candidate lets the agent bank that evidence next to the
    // candidate and hand the whole burst to the fitter at promotion (deferred commitment: choose the
    // representation, and whether to commit at all, with all the data in hand). Agents that don't
    // care simply ignore these three fields.
    std::vector<std::uint64_t> cand_of_det;        // per detection: candidate id it fed (0 = none)
    std::vector<std::uint64_t> expired_candidates; // candidate ids dropped this cycle (free their burst)
    std::vector<std::uint64_t> birth_cand_ids;     // parallel to `births`: the promoted candidate's id

    // ── One-question record (TrackerParams::one_object); every vector is sized to the detections ──
    std::vector<char>  explained;   // 1 when the one_object step assigned the detection or marked it explained (0 otherwise)
    std::vector<float> p_one;       // P(one) of the track the step chose for the detection (NaN when the step did not decide it)
    std::vector<float> assign_T;    // per ASSIGNED detection (gate or one_object): its pair's statistic T = m2_centre (+ shape_t when
                                    // shape_applied); NaN when unassigned or the track has no cov
    std::vector<float> assign_k;    // its dof argument: 2 (+ shape_k when shape_applied); NaN as assign_T
};

// Stateful multi-object tracker: carries the miss-counters and pending birth candidates across cycles.
class InstanceTracker
{
public:
    void set_params(const TrackerParams& p) { params_ = p; }
    const TrackerParams& params() const { return params_; }

    // One (detection, track) pair's gate test, with every intermediate that decided it (update() uses ok and cost; the replay's
    // gate CSV reads the rest to say WHY a pair failed).
    struct PairGate
    {
        bool  z_rejected = false;        // vertical separation gate fired (params_.z_gate_m)
        bool  has_cov = false;           // false => metric fallback gate
        bool  predicted = false;         // dets[d].predict returned a value (e measured to the predicted visible centroid)
        float e_raw_m = NAN;             // |det.xy - track.xy|
        float e_pred_m = NAN;            // |det.xy - predicted.xy| (NaN when not predicted)
        float m2_centre = NAN;           // e.S^-1.e with S = P + P_pred + r^2 I (the centre statistic actually used)
        float m2_centre_raw = NAN;       // the same with e_raw and S without P_pred (what it would be without the prediction)
        float shape_t = 0.f;             // shape statistic added (0 when not applied)
        float shape_k = 0.f;             // its dof argument to joint_gate (0 when not applied)
        bool  shape_applied = false;
        float gate = NAN;                // the threshold compared with (gate_mahalanobis or joint_gate(...))
        float S_xx = NAN, S_yy = NAN;    // S diagonal
        float cost = NAN;
        bool  ok = false;
        // diagnostic breakdown (copied from the ShapeStat when shape_applied; never read by the gate)
        float gate_mahalanobis = NAN;    // the params' centre gate
        float world_fraction = NAN;
        int   n_pts = 0;
        float t_self = 0.f, t_out = 0.f, t_top = 0.f, t_bot = 0.f;
        float x_out = 0.f, x_top = 0.f, x_bot = 0.f, v_out = 0.f, v_top = 0.f, v_bot = 0.f;
    };

    PairGate pair_gate(const DetectionView& det, const TrackView& trk) const
    {
        PairGate g;
        g.e_raw_m = (det.xy - trk.xy).norm();
        g.has_cov = trk.has_cov;
        g.gate_mahalanobis = params_.gate_mahalanobis;
        g.world_fraction = det.world_fraction;
        // Vertical separation gate: an upper-tier det never associates to a base-tier track.
        if (params_.z_gate_m > 0.0f and std::abs(det.z - trk.z) > params_.z_gate_m) { g.z_rejected = true; return g; }
        Eigen::Vector2f e = det.xy - trk.xy;
        Eigen::Matrix2f pred_cov = Eigen::Matrix2f::Zero();
        if (trk.has_cov)
        {
            if (det.predict)
                if (const auto pd = det.predict(trk); pd)
                { e = det.xy - pd->xy; pred_cov = pd->cov; g.predicted = true; g.e_pred_m = e.norm(); }
            // Innovation covariance S = P + R^2 I (fit cov + detection noise). Gating on P alone
            // makes an overconfident fit reject every real detection - see detection_noise_m.
            const float r2n = det.xy_var >= 0.0f ? det.xy_var : params_.detection_noise_m * params_.detection_noise_m;
            const Eigen::Matrix2f S = trk.cov + pred_cov + r2n * Eigen::Matrix2f::Identity();
            float m2 = e.dot(S.inverse() * e);   // squared Mahalanobis vs innovation cov
            g.m2_centre = m2;
            g.S_xx = S(0, 0); g.S_yy = S(1, 1);
            if (g.predicted)
            {
                const Eigen::Matrix2f S0 = trk.cov + r2n * Eigen::Matrix2f::Identity();
                const Eigen::Vector2f e0 = det.xy - trk.xy;
                g.m2_centre_raw = e0.dot(S0.inverse() * e0);
            }
            else g.m2_centre_raw = m2;
            float gate = params_.gate_mahalanobis;
            if (params_.shape_gate and trk.shape.has_value() and det.pts != nullptr)
            {   // size/height + self-body (shape_gate.h): the joint statistic at the centre gate's tail probability
                const auto st = rc::assoc::shape_statistic(*trk.shape, *det.pts, params_.shape_edge_var, det.world_fraction);
                m2 = static_cast<float>(double(m2) + st.t);
                gate = static_cast<float>(rc::assoc::joint_gate(params_.gate_mahalanobis, st.k));
                g.shape_applied = true; g.shape_t = static_cast<float>(st.t); g.shape_k = static_cast<float>(st.k);
                g.n_pts = st.n_pts;
                g.t_self = float(st.t_self); g.t_out = float(st.t_out); g.t_top = float(st.t_top); g.t_bot = float(st.t_bot);
                g.x_out = st.x_out; g.x_top = st.x_top; g.x_bot = st.x_bot; g.v_out = st.v_out; g.v_top = st.v_top; g.v_bot = st.v_bot;
            }
            g.gate = gate;
            g.ok = std::isfinite(m2) and m2 <= gate;   // gate is ALWAYS m^2 (or its joint extension)
            if (params_.nll_cost)
            {
                // Gaussian NLL cost 1/2(m^2 + ln|S|); +1/2 d ln(2 pi) constant dropped (argmin-neutral).
                const float detS = S.determinant();
                g.cost = 0.5f * (m2 + std::log(std::max(detS, 1e-12f)));
            }
            else
                g.cost = m2;
        }
        else
        {
            const float r2 = e.squaredNorm();
            g.gate = params_.gate_fallback_m;
            g.ok = r2 <= params_.gate_fallback_m * params_.gate_fallback_m;
            g.cost = r2;
        }
        return g;
    }

    // Run one cycle: gate → greedy 1-to-1 associate → negative-information death → persisted-candidate birth.
    // `hold_births` (WAIT): candidates keep maturing and keep their evidence, but none is promoted this cycle — an
    // agent holds births while it cannot yet decide where a birth would belong (no room outline). The first cycle
    // the hold is lifted, a candidate that already carries birth_frames of evidence is born on its next detection.
    TrackerResult update(const std::vector<TrackView>& tracks,
                         const std::vector<DetectionView>& dets,
                         bool hold_births = false)
    {
        TrackerResult out;
        out.assignment.assign(dets.size(), -1);
        out.cand_of_det.assign(dets.size(), 0);
        out.explained.assign(dets.size(), 0);
        out.p_one.assign(dets.size(), std::numeric_limits<float>::quiet_NaN());
        out.assign_T.assign(dets.size(), std::numeric_limits<float>::quiet_NaN());
        out.assign_k.assign(dets.size(), std::numeric_limits<float>::quiet_NaN());

        // ── 1. Gated cost for every (det, track) pair (pair_gate) ───────────────────────────────
        struct Pair { float cost; int det; int trk; };
        std::vector<Pair> pairs;
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
            for (int t = 0; t < static_cast<int>(tracks.size()); ++t)
                if (const PairGate g = pair_gate(dets[d], tracks[t]); g.ok)
                    pairs.push_back({g.cost, d, t});

        // ── 2. Greedy global 1-to-1: lowest cost first, each det+track used once ──────────────────
        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b){ return a.cost < b.cost; });
        std::vector<bool> det_used(dets.size(), false), trk_used(tracks.size(), false);
        for (const auto& p : pairs)
        {
            // Each detection is used at most once. A track is used at most once too UNLESS multi-detection
            // fusion is on, in which case a track may absorb several detections (trk_used then only records
            // "this track was supported" for the death timer below, and never blocks a further match).
            if (det_used[p.det]) continue;
            if (trk_used[p.trk] and not params_.multi_det_per_track) continue;
            out.assignment[p.det] = p.trk;
            det_used[p.det] = true;
            trk_used[p.trk] = true;
        }

        // ── 2b. EXPLAIN BEFORE BIRTH (TrackerParams::one_object): before the death step, so an explaining track is not charged a miss ──
        if (params_.one_object)
            for (int d = 0; d < static_cast<int>(dets.size()); ++d)
            {
                if (out.assignment[d] != -1) continue;
                int best = -1; double best_p = std::numeric_limits<double>::quiet_NaN();
                for (int t = 0; t < static_cast<int>(tracks.size()); ++t)
                {
                    if (pair_gate(dets[d], tracks[t]).z_rejected) continue;
                    const double p = params_.one_object(d, tracks[t], std::span<const DetectionView>(dets));
                    if (std::isnan(p)) continue;
                    if (best < 0 or p > best_p) { best = t; best_p = p; }
                }
                if (best < 0 or not (best_p > 0.5)) continue;
                out.explained[d] = 1;
                out.p_one[d] = static_cast<float>(best_p);
                if (trk_used[best] and not params_.multi_det_per_track) continue;   // the track is taken: mark only
                out.assignment[d] = best;
                det_used[d] = true;
                trk_used[best] = true;
            }

        // The pair statistic of every ASSIGNED detection (gate or one_object), for the log.
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
        {
            if (out.assignment[d] < 0) continue;
            const PairGate g = pair_gate(dets[d], tracks[out.assignment[d]]);
            if (not g.has_cov or std::isnan(g.m2_centre)) continue;
            out.assign_T[d] = g.m2_centre + (g.shape_applied ? g.shape_t : 0.0f);
            out.assign_k[d] = 2.0f + (g.shape_applied ? g.shape_k : 0.0f);
        }

        // ── 3. DEATH: a track unsupported WHILE it should be visible accrues misses; retire past
        //        death_frames. If it is NOT expected_visible (out of the camera frustum), the miss
        //        timer is HELD — out-of-FoV absence is not evidence of removal, so it persists.
        std::unordered_map<std::uint64_t, int> next_miss;
        for (int t = 0; t < static_cast<int>(tracks.size()); ++t)
        {
            const std::uint64_t id = tracks[t].id;
            if (trk_used[t]) { next_miss[id] = 0; continue; }
            if (not tracks[t].expected_visible) { next_miss[id] = miss_count_[id]; continue; }   // hold
            const int miss = miss_count_[id] + 1;
            if (miss >= params_.death_frames) out.deaths.push_back(id);
            else                              next_miss[id] = miss;
        }
        miss_count_.swap(next_miss);   // drops counters for tracks that vanished (already deleted)

        // ── 4. BIRTH: unassigned detections, persisted across frames, far from tracks + each other ──
        std::vector<Candidate> next_cand;
        const auto far_from_tracks = [&](const Eigen::Vector2f& xy, float z)
        {
            for (const auto& t : tracks)
            {
                // A track stacked far above/below (a different tier) does not block a birth here.
                if (params_.z_gate_m > 0.0f and std::abs(t.z - z) > params_.z_gate_m) continue;
                if ((t.xy - xy).norm() < params_.birth_min_sep_m) return false;
            }
            return true;
        };
        for (int d = 0; d < static_cast<int>(dets.size()); ++d)
        {
            if (out.assignment[d] != -1) continue;            // explained by an existing instance
            if (out.explained[d]) continue;                   // the one_object step marked it: no candidate, no streak
            if (not dets[d].birthable) continue;              // low-trust evidence may refine, never spawn
            const Eigen::Vector2f& xy = dets[d].xy;
            if (not far_from_tracks(xy, dets[d].z)) continue; // sits on top of a same-tier track → not new

            // Match to a pending candidate (carried from prior frames). Classic: within birth_match_m. With a per-source
            // variance (either side's var ≥ 0): the smallest Mahalanobis distance over the summed variances, inside the gate.
            const float dn2 = params_.detection_noise_m * params_.detection_noise_m;
            const float var_d = dets[d].xy_var >= 0.0f ? dets[d].xy_var : dn2;
            const auto cand_match = [&](const Candidate& c, float& score)
            {
                const float r2 = (c.xy - xy).squaredNorm();
                if (c.var < 0.0f and dets[d].xy_var < 0.0f) { score = std::sqrt(r2); return score < params_.birth_match_m; }
                const float vs = (c.var >= 0.0f ? c.var : dn2) + var_d;
                score = r2 / std::max(vs, 1e-9f);
                return score <= params_.gate_mahalanobis;
            };
            const auto fuse = [&](Candidate& c)
            {
                if (c.var < 0.0f and dets[d].xy_var < 0.0f) { c.xy = xy; return; }   // classic: the latest position
                const float vc = c.var >= 0.0f ? c.var : dn2;
                const float wc = 1.0f / std::max(vc, 1e-9f), wd = 1.0f / std::max(var_d, 1e-9f);
                c.xy  = (c.xy * wc + xy * wd) / (wc + wd);
                c.var = 1.0f / (wc + wd);
            };
            // Evidence from a second sensor, SAME frame, for a candidate this frame already advanced: it accrues to that one
            // candidate (independent sensors) instead of being dropped as a duplicate or seeding a second candidate.
            bool merged = false;
            for (std::size_t k = 0; k < next_cand.size() and not merged; ++k)
                {
                    float sc;
                    if (next_cand[k].sensor == dets[d].sensor or (next_cand[k].var < 0.0f and dets[d].xy_var < 0.0f) or not cand_match(next_cand[k], sc)) continue;
                    next_cand[k].streak += look_weight(next_cand[k], dets[d]);
                    next_cand[k].sensor = dets[d].sensor;
                    fuse(next_cand[k]);
                    out.cand_of_det[d] = next_cand[k].id;
                    if (next_cand[k].streak >= params_.birth_frames and not hold_births)
                    {
                        out.births.push_back(d);
                        out.birth_cand_ids.push_back(next_cand[k].id);
                        next_cand.erase(next_cand.begin() + static_cast<std::ptrdiff_t>(k));
                    }
                    merged = true;
                }
            if (merged) continue;
            int best = -1; float best_r = std::numeric_limits<float>::max();
            for (int c = 0; c < static_cast<int>(candidates_.size()); ++c)
            {
                if (candidates_[c].claimed) continue;
                float sc;
                if (cand_match(candidates_[c], sc) and sc < best_r) { best_r = sc; best = c; }
            }
            Candidate cand;
            if (best >= 0) { cand = candidates_[best]; candidates_[best].claimed = true; }
            else           { cand.id = ++next_cand_id_; cand.var = dets[d].xy_var; }   // fresh blob → new identity for its burst
            if (best >= 0) fuse(cand); else cand.xy = xy;
            cand.sensor = dets[d].sensor;
            if (best < 0) { cand.streak = 0.0f; cand.looks.clear(); }
            cand.streak += look_weight(cand, dets[d]);   // accumulate birth evidence (ET1: worth the look's N_eff when stamped)

            // Don't let two fresh dets seed the same birth this frame.
            bool dup = false;
            for (const auto& nc : next_cand)
                if ((nc.xy - xy).norm() < params_.birth_min_sep_m) { dup = true; break; }
            if (dup) continue;

            // This detection's evidence belongs to `cand` — the agent banks its mask cloud under this id.
            out.cand_of_det[d] = cand.id;

            if (cand.streak >= params_.birth_frames and not hold_births)
            {
                out.births.push_back(d);                      // promote: spawn an instance from this det
                out.birth_cand_ids.push_back(cand.id);        // …and hand over its accumulated burst
            }
            else
                next_cand.push_back(cand);                    // keep maturing
        }

        // EXPIRY: every id carried into this cycle that is neither still maturing nor promoted is gone
        // (blob vanished, or lost the anti-duplicate test) — tell the agent so it can free the burst.
        // Computed against the survivor set rather than the `claimed` flag so the `dup`-drop path, which
        // claims a candidate and then abandons it, cannot leak a bank entry.
        for (const auto& c : candidates_)
        {
            if (c.id == 0) continue;                          // pre-existing candidate from an older build
            bool survives = false;
            for (const auto& nc : next_cand)      if (nc.id == c.id) { survives = true; break; }
            if (not survives)
                for (const auto id : out.birth_cand_ids) if (id == c.id) { survives = true; break; }
            if (not survives) out.expired_candidates.push_back(c.id);
        }
        candidates_.swap(next_cand);                          // unmatched candidates expire (blob gone)

        return out;
    }

    void reset() { miss_count_.clear(); candidates_.clear(); }

private:
    // `id` is a tracker-local monotonic identity for a pending birth, stable across the frames it
    // matures over. It is the key an agent banks the candidate's mask clouds under (see TrackerResult).
    struct Candidate { std::uint64_t id = 0; Eigen::Vector2f xy = Eigen::Vector2f::Zero();
                       float streak = 0.0f; bool claimed = false;
                       float var = -1.0f; int sensor = 0;    // var < 0 ⇒ classic candidate (no per-source variance yet)
                       std::map<int, rc::capture::LookHistory> looks; };   // ET1: this candidate's looks, per sensor

    // ET1: what this detection adds to the candidate's streak. Unstamped, no ACF / scene time, or no evidence (a stale frame's 0):
    // birth_evidence as before. Otherwise birth_evidence × the look's nominal-look worth on the candidate's history for that sensor.
    float look_weight(Candidate& c, const DetectionView& d) const
    {
        if (params_.look_acf == nullptr or params_.scene == nullptr or d.wall_ms == 0 or not (d.birth_evidence > 0.0f))
            return d.birth_evidence;
        return d.birth_evidence * c.looks[d.sensor].add(d.wall_ms, *params_.scene, *params_.look_acf);
    }

    TrackerParams                          params_;
    std::unordered_map<std::uint64_t, int> miss_count_;   // track id → consecutive unsupported frames
    std::vector<Candidate>                 candidates_;   // pending births (not yet promoted)
    std::uint64_t                          next_cand_id_ = 0;   // never reused; 0 means "no candidate"
};

}  // namespace rc
