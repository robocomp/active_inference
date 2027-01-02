/*
 *  wall_map.h — Closed-polygon room model: an ordered CCW cycle of wall landmarks, refined by
 *  evidence and changed structurally only by splice jumps.
 *
 *  MODEL
 *  -----
 *  The state is an ordered CCW cycle of wall landmarks — Hesse lines n(phi)*p = d (2-D analogue
 *  of S-Graphs+ plane landmarks, Bavle et al., arXiv 2212.11770) — whose consecutive intersections
 *  are the polygon vertices. Every wall is an edge of the room.
 *
 *  INITIALISATION
 *  --------------
 *  The first scan's oriented bounding box seeds a rectangle (initialize_rect): four walls, cyclic
 *  order, theta0 from the box. rect_prior_sigma_* sets the prior strength (strong enough to anchor
 *  yaw from frame 1, weak enough for data to move every side).
 *
 *  EVIDENCE, LIKELIHOOD, PRIOR
 *  ---------------------------
 *  Segments (wall_segmenter) associate to model edges by a Mahalanobis test on (phi, d) including
 *  segment noise, edge uncertainty, pose uncertainty, and model-error map_sigma. Associated points
 *  become solver wall factors; the hierarchical Manhattan prior (theta0 + per-edge class) softly
 *  constrains angles (a chamfer keeps k = -1 and no factor).
 *
 *  STRUCTURE JUMPS
 *  ---------------
 *  Unexplained segments accumulate as candidates; a candidate earning decisive dF (> birth_nats,
 *  seen from >= 2 poses) proposes a splice:
 *    - notch/extension on host edge E: [E, jog, C, jog, E] (E appears twice);
 *    - corner cut with a neighbour: [E, jog, C, N] or [P, C, jog, E], or obliquely [E, C, N] (k = -1).
 *  A variant commits only if the resulting cycle builds a simple CCW polygon. Failed proposals
 *  increment splice_rejected.
 *
 *  EXISTENCE (STEP-BACK OPERATOR, PER EXTENT BIN)
 *  ----------------------------------------------
 *  Each beam crossing an edge's extent updates the bin it crosses: on-wall supports, beyond refutes
 *  (* P(detect)), short is occlusion and holds. Dead end bins shrink the extent; an edge whose
 *  testable span vanishes dies at -birth_nats and is spliced out (heal_order collapses parallel
 *  neighbours).
 *
 *  `information` is the carried (phi, d) precision. It grows only when a window slot is dropped
 *  (gn::absorb_wall_observations); live window factors enter the solve directly.
 */
#pragma once
#include <unordered_map>

#include <Eigen/Dense>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <array>

#include "wall_segmenter.h"

namespace rc::wallmap
{
    struct Params
    {
        float manhattan_sigma_rad = 2.0f * static_cast<float>(M_PI) / 180.f;  // σ_ε of the room↔wall factor
        float manhattan_off_prior = 0.1f;   // prior mass of "this wall obeys no class" (a chamfer)
        // A/B switch (default off): hold theta0 to its initial gauge reference at gauge precision
        // instead of damping theta0 toward its current value.
        bool  gauge_on_theta0   = false;
        // Spare a wall whose testable span falls below 2 bins if any surviving bin holds positive
        // evidence (default off: sparing short walls can leave near-parallel pairs with diverging corners).
        bool  span_kill_respects_support = false;
        // Add a fused twin candidate's information to the wall (off updates mean only).
        bool  twin_fuse_information = true;
        // Diagnostic A/B: stop accumulating carried `information`.
        bool  no_gate_ratchet   = false;
        // Test each segment against the leave-one-out residual after removing the shared pose error
        // estimated from the other segments (see wall_map.cpp).
        bool  common_mode_gate    = false;
        // Weak prior on the shared pose correction (keeps 3x3 invertible along unobserved directions;
        // not the pose covariance).
        float cmode_prior_sigma_xy  = 1.0f;                                  // m
        float cmode_prior_sigma_phi = 30.f * static_cast<float>(M_PI) / 180.f;  // rad
        // Common-mode saturation on carried wall covariance: Sigma_carried = Lambda_accum^-1 + diag(sat^2).
        // 0 disables saturation (raw accumulation).
        float carry_sat_sigma_d   = 0.0f;   // m
        float carry_sat_sigma_phi = 0.0f;   // rad
        // Keep a wall's opposite-side class partner as a solver variable even without window associations.
        bool  pair_partner_active = false;
        // Refuse an existence death that would shorten the cycle below 4 edges (matching try_down_jumps).
        bool  death_floor       = true;
        // A/B switch (default off): Schur-complement the dropped slot's pose in absorb_wall_observations
        // instead of keeping the conditional 2x2 wall block.
        bool  absorb_schur      = false;
        // A/B switch (default off): use one line-to-line factor per (slot, wall) (S-Graphs+ Eq. 6 in 2-D)
        // instead of per-point wall factors.
        bool  wall_line_factor  = false;
        // Scan/pose timing uncertainty (s); adds (omega * scan_timing_sigma_s)^2 to heading variance in
        // observe(). Default 0 (inert).
        float scan_timing_sigma_s   = 0.0f;    // s — scan/pose timing uncertainty, one LiDAR period
        // Per-segment common-mode floor added to line fit covariance so sigma does not collapse as 1/sqrt(N).
        float line_common_sigma_d   = 0.010f;                              // m
        float line_common_sigma_phi = 0.5f * static_cast<float>(M_PI) / 180.f;  // rad
        // Systematic model-error covariance between views; enters association, candidate matching, and merge
        // (never solver factors).
        float map_sigma_d       = 0.04f;    // m
        float map_sigma_phi_rad = 1.0f * static_cast<float>(M_PI) / 180.f;
        float assoc_chi2  = 5.991f;         // χ²₂ @95% — segment↔edge and segment↔candidate gate ⚠
        float merge_chi2  = 5.991f;         // χ²₂ @95% — two edges statistically one ⚠
        float obs_sigma   = 0.05f;          // m — σ_obs of the wall point factor (RoomConcept.ObsSigma)
        float huber_delta = 0.15f;          // m — its Huber knee (RoomConcept.HuberDelta)
        float sensor_range = 15.f;          // m — extent of the uniform prior on d (Occam term)
        float birth_nats  = 4.605f;         // ln 100 — decisive Bayes factor ⚠ decision constant
        int   birth_min_frames = 2;         // a jump needs a second view (tracker-only birth)
        // ── FREEZE THE LAYOUT once it first becomes publishable (RoomShape.FreezeLayoutWhenPublishable)
        // An EXPERIMENT switch, not a modelling term, and off by default. It answers one question:
        // does everything downstream behave as predicted when the map is held still? A map that has
        // closed, been re-anchored and passed the publish bar is then treated as given — walls stop
        // moving and stop gaining information, none are born or die, and no re-derivation runs — so
        // the localiser is solving against a fixed room, as it does in Given mode, but against a room
        // this run measured rather than one loaded from a file. Association and the per-association
        // residual log keep running: with the geometry pinned, that residual stops being a post-fit
        // statistic and becomes a real measurement of how far the scan falls from a fixed wall.
        bool  freeze_when_publishable = false;
        int   max_candidates = 32;
        float publish_corner_sigma = 0.06f; // m — every derived corner must be this sharp to publish
        // Irreducible corner systematic variance added in intersect_walls:
        //   sigma_eff^2 = sigma_statistical^2 + corner_model_sigma^2
        // ⚠ TODO: re-measure on real data rather than assuming the synthetic sensor value.
        float corner_model_sigma = 0.02f;   // m
        // OBB rectangle initialisation prior: wide enough in angle to tolerate non-convex OBB tilt.
        float rect_prior_sigma_d       = 0.50f;  // m — per-side offset prior strength
        float rect_prior_sigma_phi_rad = 15.0f * static_cast<float>(M_PI) / 180.f;
        // A candidate span end within this of a host edge's end "reaches the corner" — a corner-cut
        // splice instead of a notch. ⚠ a tolerance, tied to extent noise at range.
        float splice_end_tol = 0.5f;        // m
        // Stub jumps: a free-standing interior wall (spur) the boundary wraps around — spliced as
        // the THREE-wall sequence [E, near-face, tip, far-face, E]. Selection against the notch
        // family is no longer a fragile tie-break: the two classes differ over exactly ONE
        // observable region (the strip BEHIND the candidate face), so the global ΔF comparison
        // reduces to free-grid evidence there — free cells CONNECTED to the robot's own free
        // component assert the wrap, occupied cells refute it, and stale disconnected free space
        // (a sealed-off room change: the grid never forgets) is silent. See try_splice.
        bool  enable_stub_jumps = true;
        float stub_thickness = 0.12f;       // m — thin-wall prior thickness of a stub; evidence refines it
        // ⚠ decision constant: net connected-free fraction behind the face above which the room
        // provably wraps (only stub variants offered) and below which it provably does not (only
        // boundary variants offered).
        float stub_free_behind_min = 0.25f;
        // Order-quantized growth priced by two-part description length (WallMap::edge_code_nats):
        // Manhattan edge = ln(4) + ln(2*sensor_range / cell); off-class = ln(2*pi*sensor_range / cell) + offset.
        // ⚠ Structural edge counts for replacements and spur wraps.
        int   replace_code_edges = 1;
        int   wrap_code_edges    = 2;
        // Level 2 residual pass (published copy only, never mutates live map): connected interior matter or
        // exterior free zones attached to an edge propose rectangular steps priced by edge_code_nats.
        bool  enable_level2 = true;
        // Fit the three axis-aligned step faces to raw returns (per-face median) instead of keeping cell boxes.
        bool  level2_fit = true;
        // Minimum physical feature dimension (m) kept by level 2 (thinnest represented wall).
        float level2_min_m = 0.07f;
        // Minimum clearance (cells) from published edges for a cell to count as a level-2 residual.
        float level2_clear_cells = 1.5f;
        // Forward-model beam referee (Thrun 2003): logs forward log-likelihood delta alongside each
        // judge decision without deciding structure. ⚠ Mixture weights and sigma are hand values until EM-learned.
        bool  forward_referee = false;      // store beams (~20 B each)
        bool  referee_log     = false;      // score every judged decision
        float beam_w_hit   = 0.80f;
        float beam_w_short = 0.10f;         // w_rand = 1 − w_hit − w_short
        float beam_sigma_m = 0.03f;         // hit width — range noise plus the polygon's own error
        std::size_t beam_store_max = 800000;   // ring buffer size
        // Fraction of code length refunded on a down-jump (1.0 = full two-part code; < 1 adds hysteresis).
        float order_keep_fraction = 1.0f;
        // Veto limit (nats above birth seed) on observed existence support that contour adoption may drop
        // under adopt_judge == 0. ⚠ Threshold ≈ two fully-observed bins.
        float adopt_surrender_nats = 9.f;
        // Charge a splice for observed existence support erased when its new cycle drops a wall.
        bool  splice_surrender = true;
        // Charge contour adoption surrender per dropped extent bin rather than whole-line disappearance (default off).
        bool  surrender_by_extent = false;
        // Contour adoption judge:
        //   0 = grid-IoU margin (+0.02) or health waiver, subject to adopt_surrender_nats veto;
        //   1 = energy dE > 0 (grid + support_in - surrender - code);
        //   2 = adopt any closed cycle (bench only);
        //   3 = energy with grid-uncertainty margin dE > adopt_sigma_k * sqrt(e_var).
        int  adopt_judge  = 0;
        // Significance multiplier (standard deviations of dE) for adopt_judge == 3.
        float adopt_sigma_k = 2.f;
        // Trial adoption (sequence judge): if the primary judge refuses a closed cycle with dE > 0,
        // snapshot the incumbent and keep the challenger iff it still beats the snapshot after trial_frames.
        bool  trial_adoption = true;
        // Duration (observed frames) of a trial adoption window.
        int   trial_frames = 40;
        // Require corner-sharpness gain (2*ln(sigma_old/sigma_new)) to beat added code length in the health waiver.
        bool adopt_waiver_priced = true;
        bool adopt_repair = false;
        // Strict Manhattan: main-lines stage admits only Manhattan-classed walls; oblique candidates stay
        // in the candidate bank / corner_residue for postprocessing. ⚠ Gate on off-axis deviation.
        bool  manhattan_strict = true;
        float manhattan_gate_rad = 10.f * static_cast<float>(M_PI) / 180.f;
        float manhattan_gain = 1.f;         // bench-only scale on the in-loop Manhattan factor
        // Global mixture search for theta0 (WallMap::update_theta0); default off.
        bool  theta0_posterior = false;
        bool  debug_splice = false;         // diagnostic prints from try_splice (bench use)
        // Global re-derivation cadence (re_derive): runs periodically or after accumulated splice rejections.
        // ⚠ Cadence constants.
        bool  enable_rederive          = true;
        int   rederive_every_frames    = 40;
        int   rederive_after_rejections = 30;
        // ── Existence (the step-back operator), per extent bin — see the header comment ──────────
        float exist_refute_pdet = 0.5f;     // P(detect): weight of a pass-through vs a support ⚠
        float exist_bin_m       = 0.25f;    // m — extent bin width (spatial resolution of refutation)
        // Line claims (stub face, spur wrap, surrender) use per-bin nats (<= 1/frame, saturating at birth_nats);
        // boundary splices use grid cell log-odds.
    };

    struct WallLandmark
    {
        std::uint64_t id = 0;
        int   k = -1;                       // Manhattan class, −1 ⇒ no room↔wall factor
        float phi = 0.f, d = 0.f;           // map frame; n(φ) points INTO the room
        Eigen::Matrix2f information = Eigen::Matrix2f::Zero();   // carried (φ, d) precision
        // Absorbed prior from dropped slots in information form (Lambda, mu): zero at birth,
        // populated only by gn::absorb_wall_observations (fused at merges, transformed at reanchor).
        // Only prior_info enters the solver; `information` is used for gating and corner sigma.
        Eigen::Matrix2f prior_info = Eigen::Matrix2f::Zero();
        Eigen::Vector2f prior_mu = Eigen::Vector2f::Zero();
        float manhattan_var = 0.f;          // σ_ε² in force for this wall's room factor (0 ⇒ off)
        float room_factor_dF = 0.f;         // converged cost of that factor, nats (diagnostic)
        bool  has_extent = false;
        float s_min = 0.f, s_max = 0.f;     // tangent coordinates of the observed extent
        int   frames_seen = 0;
        int   points_seen = 0;
        std::int64_t last_seen_ms = 0;      // last frame a segment associated to this edge
        std::int64_t born_ms = 0;           // creation time — the freshness reference for evidence about this edge
        // Existence log-odds (nats), PER extent bin of width Params::exist_bin_m; bins_s0 is bin 0's
        // lower edge. exist_lodds is the summary (max over bins). Seeded at birth with birth_nats; a
        // bin dies below −birth_nats; dead END bins shrink the extent; no testable span ⇒ death.
        float exist_lodds = 0.f;
        std::vector<float> exist_bins;
        float bins_s0 = 0.f;

        Eigen::Vector2f normal() const { return linefit::normal_of(phi); }
        Eigen::Vector2f tangent() const { return linefit::tangent_of(phi); }
        linefit::Line2D line() const { linefit::Line2D l; l.normal = normal(); l.d = d; return l; }
    };

    /// A line no edge explains, accumulated across frames until the model comparison proposes a jump.
    struct Candidate
    {
        float phi = 0.f, d = 0.f;
        Eigen::Matrix2f information = Eigen::Matrix2f::Zero();
        int   frames = 0;
        int   npts = 0;
        float gain = 0.f;                   // Σ point_gain_nats of its points about the fused line (nats) — BIRTH only
        float s_min = 0.f, s_max = 0.f;
        // Line support in the one currency: per extent bin (width Params::exist_bin_m from bins_s0),
        // at most one nat per frame, saturating at birth_nats. What a splice may SPEND; a wall born
        // from this candidate inherits it on top of its seed.
        std::vector<float> bins;
        float bins_s0 = 0.f;
        float evidence() const { float e = 0.f; for (float b : bins) e += b; return e; }
        int   this_frame_seg = -1;          // segment index that updated it THIS frame (−1 none)
        std::int64_t first_ms = 0, last_ms = 0;
    };

    /// One slot's observation of one edge, in the ROBOT frame of that slot. Consumed by
    /// gn::WallPointFactor. Points are copied (not indexed) because old slots are subsampled.
    struct WallAssoc
    {
        std::uint64_t wall_id = 0;
        Eigen::Matrix<float, Eigen::Dynamic, 2> pts;
        Eigen::VectorXf weights;            // range/incidence weights, mean 1 over the slot
        float pda = 1.f;                    // association posterior
        // Median signed perpendicular residual of this segment's returns about the fitted wall (m, map frame):
        // n*(R*p + t) - d (positive = returns fall short on the room side). Fit-health diagnostic only —
        // post-fit residual cannot measure absolute accuracy against ground truth.
        float resid_med = 0.f;
        int   resid_n   = 0;

        // ── THE SEGMENT AS A LINE MEASUREMENT, in the SENSOR frame ──────────────────────────────
        // (phi, d) of the fitted line and its Fisher information, so the solver can compare a LINE
        // with a LINE instead of summing per-point residuals. This is S-Graphs+'s plane-to-plane
        // constraint (Bavle et al. 2212.11770 Eq. 6) in 2-D: the N points are compressed into one
        // measurement before they reach the graph, and the measurement carries its own covariance.
        // Kept in the SENSOR frame on purpose — there the noise is the sensor's and nothing else,
        // whereas a map-frame residual's covariance also depends on where the map origin happens to
        // be. The solver transforms the WALL into this frame instead.
        // These were already computed for the association gate and then thrown away.
        float seg_phi = 0.f, seg_d = 0.f;
        Eigen::Matrix2f seg_info = Eigen::Matrix2f::Zero();   // Lambda(phi, d), sensor frame
        bool  seg_ok = false;
    };

    struct Corner
    {
        std::uint64_t wall_a = 0, wall_b = 0;   // consecutive edges of the order
        Eigen::Vector2f p = Eigen::Vector2f::Zero();
        bool  inferred = false;             // kept for the viewer contract
        float sigma = 0.f;                  // largest σ of the corner position (m), from the edges' information
    };

    struct Polygon
    {
        std::vector<Eigen::Vector2f> verts;      // CCW; edge i runs from verts[i] to verts[i+1]
        std::vector<std::uint64_t>   wall_of_edge;
        std::vector<Corner>          corners;    // corners[i] is verts[i]
        /// Per EDGE i (verts[i] → verts[i+1]): the covariance of its wall's (φ, d), STATISTICAL part only (the model
        /// term is added where it is published). NaN when the edge has no wall of its own (a level-2 step edge) or the
        /// wall's information is not positive definite. Published, moved to the edge midpoint, as delimiting_polygon_cov.
        std::vector<Eigen::Matrix2f> wall_cov;
        bool closed = false;
        bool publishable = false;
        std::vector<int> crossing_edges;         // edge indices involved in self-crossings (repair input)
        float worst_corner_sigma = 0.f;
        std::string status;                      // human-readable: why not closed/publishable
    };

    /// Why a jump was just committed — the line to read when the map misbehaves.
    struct BirthInfo
    {
        std::uint64_t id = 0;               // the new C edge
        float phi = 0.f, d = 0.f;
        int   npts = 0, frames = 0;
        float dF = 0.f;
        std::uint64_t nearest_wall = 0;     // host edge of the splice
        float nearest_chi2 = -1.f;          // (CSV contract; −1 when not computed)
        int   seg = -1;                     // segment index that completed the jump (z attribution)
    };

    struct FrameResult
    {
        std::vector<int>   seg_to_wall;     // per segment: index into walls, or −1
        std::vector<float> seg_pda;
        // DIAGNOSTIC: per segment, the best wall's chi2 and WHY. Association is a two-sided test and
        // when it fails silently there is no way to tell a wrong innovation from a shut gate.
        std::vector<float> seg_best_chi2;      // inf = no wall was even offered
        std::vector<float> seg_best_dphi;      // rad, innovation to that wall
        std::vector<float> seg_best_dd;        // m
        std::vector<float> seg_best_sig_phi;   // rad, sqrt of the gate's phi variance
        std::vector<float> seg_best_sig_d;     // m
        std::vector<WallAssoc> assoc;       // for the newest slot (robot frame)
        int births = 0;                     // committed splices
        std::vector<BirthInfo> births_info;
        int splice_rejected = 0;            // qualified candidates no valid splice could place
        struct DeathInfo { std::uint64_t id = 0; float lodds = 0.f; int frames_seen = 0; int points_seen = 0; };
        int deaths = 0;
        std::vector<DeathInfo> deaths_info;
        int twins_fused = 0;                // candidates that turned out to BE an existing edge
        int segments_associated = 0;
        int merged = 0;
        int candidates = 0;
        int unexplained_points = 0;
        std::vector<int> seg_to_candidate; // per segment: candidate index or −1 (display)
    };

    class WallMap
    {
    public:
        /// Projection EM at the map layer: re-estimate theta0 (weighted mean class-corrected
        /// orientation — the shared-angle M-step) and project every classified wall onto its class
        /// axis about its own extent centre. Call after each solve; the published polygon is then
        /// exactly Manhattan by construction while the solver stays soft.
        void enforce_manhattan();
        /// The OUTPUT-stage projection: the same operation on a COPY, returning its polygon.
        /// The model and solver stay soft (six mutating variants measurably degraded pose and
        /// structure); only what is PUBLISHED is exactly Manhattan.
        Polygon manhattan_polygon() const;
        /// manhattan_polygon() with `extra` (φ, d) information added first, on a COPY — the PUBLISHED layout as
        /// the publish test sees it (carried + live window). Without this the viewer and the decision disagree:
        /// parked, the carried numbers are still the rectangle prior (corner sigma ~0.95 m, "not publishable")
        /// while the room has in fact been published at 2 cm.
        Polygon manhattan_polygon_with(const std::unordered_map<std::uint64_t, Eigen::Matrix2f>& extra) const;

        /// True iff every wall in `p` is better explained by its Manhattan class (0.5*eps^2/var) than
        /// by the off-class prior (-log(manhattan_off_prior)). Optionally reports worst disagreement.
        bool cycle_manhattan_converged(const Polygon& p, float* worst_nats = nullptr,
                                       std::uint64_t* worst_wall = nullptr) const;
        /// One stored range measurement in the map frame (forward-model referee).
        struct Beam { Eigen::Vector2f o, d; float r; };
        std::vector<Beam> beams;
        std::size_t beam_next_ = 0;
        int frames_observed_ = 0;
        /// A judged structure change, both polygons in the map frame, with the incumbent judge's
        /// evidence and cost, and the forward model's Δ log-likelihood and the code-length cost it
        /// would apply. The bench compares both verdicts with the truth.
        struct Decision
        {
            const char* site = "";
            int frame = 0;
            bool accepted = false;
            float evidence = 0.f, cost = 0.f;   // the incumbent judge: accepted ⇔ evidence > cost
            float fwd_dll = 0.f, fwd_cost = 0.f; // the forward referee's verdict ⇔ fwd_dll > fwd_cost
            std::vector<Eigen::Vector2f> cur, trial;
        };
        mutable std::vector<Decision> decisions;
        /// log p(z | polygon) of one beam: ray-cast to the first edge, then the beam mixture.
        float beam_loglik(const Beam& b, const std::vector<Eigen::Vector2f>& poly) const;
        /// Σ over beams crossing the disagreement box of [log p(z | trial) − log p(z | cur)].
        float forward_delta(const std::vector<Eigen::Vector2f>& cur, const std::vector<Eigen::Vector2f>& trial) const;
        /// Log one decision with both judges' verdicts (no-op unless Params::forward_referee).
        void referee(const char* site, bool accepted, float evidence, float cost, float fwd_cost,
                     const std::vector<Eigen::Vector2f>& cur, const std::vector<Eigen::Vector2f>& trial) const;
        /// LEVEL 2 (Params doc): decorate a published polygon with the rectangular steps that its
        /// residual zones pay for. Pure: reads the grid, returns a new polygon.
        Polygon decorate(const Polygon& pub) const;
        Params params;

        /// An outline adopted on trial, with the state to put back if it does not survive. The
        /// GRID is deliberately not part of it: sensor evidence is never rolled back, and the whole
        /// point is that the verdict is passed on a later, better grid than the proposal was.
        struct Trial
        {
            bool open = false;
            int  frames_left = 0;
            int  opened_at = 0;
            float dE_at_open = 0.f;
            std::vector<WallLandmark>  walls;        // the incumbent, as it was
            std::vector<std::uint64_t> order;
            std::vector<Candidate>     candidates;
            // The two outlines that were actually in dispute, frozen at the moment of the proposal.
            // The verdict re-scores THESE on the later grid, so neither side gets credit for what
            // the map did afterwards — the trial decides the question that was asked, not which of
            // two maps had the better window.
            std::vector<Eigen::Vector2f> inc_verts, cha_verts;
            // The non-grid halves of the energy, as they stood at the proposal. The verdict updates
            // ONLY the grid term, so it re-asks the same question on better evidence rather than a
            // different, easier one. Without them the survival test was scored on grid AREA alone,
            // where a 13 cm partition three metres long is worth almost nothing and is therefore
            // nearly free to lose — the exact blindness that made the incumbent judge unable to see
            // the flat's partition in the first place.
            float support_in = 0.f, surrender = 0.f, code = 0.f;
        };
        Trial trial_;
        /// Decide an open trial: keep the challenger iff it still explains the CURRENT grid better
        /// than the snapshot would, else restore the snapshot. Called once the window runs out.
        void resolve_trial();

        bool  theta0_born = false;
        float theta0 = 0.f;
        float theta0_information = 0.f;
        // Rotational gauge reference: set once when theta0 is born and updated only by reanchor(),
        // never by a solve, fixing the absolute-orientation null direction when gauge_on_theta0 is on.
        float theta0_gauge = 0.f;
        bool  theta0_gauge_set = false;
        // Previous observe() call, for the turn-rate term above.
        std::int64_t last_obs_ts_ = 0;
        float        last_obs_theta_ = 0.f;
        /// One frame's PRECISION SNAPSHOT — how firm the room's estimate has become, in the units
        /// each quantity is actually held in. The freezing is not one number: the direction, the
        /// individual walls, the corners they imply and the existence of each wall all settle on
        /// their own schedules, and a failure usually shows as one of them freezing early.
        struct Precisions
        {
            int   frame = 0;
            float theta0_deg = 0.f;        // the room's reference direction
            float theta0_disp_deg = 0.f;   // spread of the observed directions about it
            float theta0_gate_deg = 0.f;   // half-width the Manhattan gate is running at
            int   n_walls = 0, n_cand = 0, n_order = 0;
            float sigma_phi_deg = 0.f;     // median over the cycle's walls
            float sigma_d_m = 0.f;         // median over the cycle's walls
            float corner_sigma_m = 0.f;    // worst corner of the cycle — the publishable test
            float corner_sigma_med_m = 0.f;// median corner: separates one bad corner from all of them
            int   corners_over_bar = 0;    // corners above corner_sigma_max (how many block publication)
            int   n_corners = 0;
            float exist_nats = 0.f;        // median wall existence log-odds
            float class_err_deg = 0.f;     // median |wall − its class|: how Manhattan it really is
        };
        Precisions precisions() const;
        /// Re-derive theta0 from the accumulated direction evidence (see the .cpp for the model).
        void update_theta0();
        // Direction evidence, accumulated from every SEGMENT ever observed, as a histogram over the
        // QUADRUPLED angle (which folds the four Manhattan classes onto one circle). Weighted by
        // each segment's own angular precision. orient_off_ carries re-anchor rotations so the
        // histogram never has to be re-binned. Map frame.
        static constexpr int kOrientBins = 180;          // 2 deg in the quadrupled angle = 0.5 deg in theta0
        std::array<double, kOrientBins> orient_hist_{};
        double orient_off_ = 0.0;
        std::vector<WallLandmark> walls;
        std::vector<Candidate>    candidates;
        /// CORNER RESIDUE: oblique segments the model explains as its own segmenter corner
        /// artifacts. Never associated, never spliceable — but preserved, because a real CHAMFER has
        /// the same signature and accumulates here persistently at its corner. The postprocessing
        /// stage (chamfers, small details) reads this ledger; the main-lines stage never does.
        std::vector<Candidate>    corner_residue;
        // ── FREE-SPACE EVIDENCE: a coarse log-odds grid the scans build directly ─────────────────
        // Every beam traverses free space and ends on matter; that is observed, not inferred. The
        // grid answers two questions the wall set cannot: WHERE the room's free region actually is
        // (the global re-derivation traces its contour), and where the FRONTIERS are (free cells
        // touching unknown — the epistemic explorer's targets, and the honest "am I done" test).
        struct FreeGrid
        {
            // Cell width (m): kept smaller than the thinnest represented wall so grazing traversals
            // do not outvote endpoint hits and carve through thin interior walls.
            float cell = 0.08f;
            float x0 = 0.f, y0 = 0.f;
            int nx = 0, ny = 0;
            std::vector<float> lodds;             // + occupied, − free, 0 unknown; clamped ±4
            // Endpoint returns per cell, counted SEPARATELY from the odds: a return localises matter
            // in the cell near-certainly, while a traversal of a partially occupied cell (a thin wall
            // shares its cell with air) is weak and explicable. A saturating scalar is ORDER-DEPENDENT
            // — a cell driven deep-free by corridor traffic before its first frontal view could never
            // climb back — so returns are kept as their own evidence and three of them assert matter
            // regardless of how many beams grazed past.
            std::vector<unsigned short> hits;
            // Timestamp (ms) of the last FULL-WEIGHT free marking per cell (−1 = never). Freshness
            // is evidence: a beam traversing a cell freely AFTER a wall face came into existence
            // proves the room continues behind that face (the stub discriminator's question); free
            // log-odds alone cannot say WHEN the cell was last actually reachable — the grid never
            // forgets, so a sealed-off room change keeps stale free cells for ever.
            std::vector<std::int64_t> free_ms;
            bool ready() const { return nx > 0; }
            int  idx(int i, int j) const { return j * nx + i; }
            bool in(int i, int j) const { return i >= 0 and i < nx and j >= 0 and j < ny; }
            Eigen::Vector2f at(int i, int j) const { return {x0 + (i + 0.5f) * cell, y0 + (j + 0.5f) * cell}; }
            void init(const Eigen::Vector2f& centre, float half_span);
            void mark(const Eigen::Vector2f& origin, const std::vector<Eigen::Vector2f>& pts_map,
                      std::int64_t ts_ms);
            bool is_occupied(int i, int j) const
            { return in(i, j) and (hits[static_cast<size_t>(idx(i, j))] >= 3 or lodds[static_cast<size_t>(idx(i, j))] > 1.5f); }
            bool is_free(int i, int j) const
            { return in(i, j) and lodds[static_cast<size_t>(idx(i, j))] < -1.f and hits[static_cast<size_t>(idx(i, j))] < 3; }
            bool is_unknown(int i, int j) const
            { return in(i, j) and std::abs(lodds[static_cast<size_t>(idx(i, j))]) < 0.5f and hits[static_cast<size_t>(idx(i, j))] < 3; }
        };
        FreeGrid fgrid;
        /// Free cells adjacent to unknown cells — where the map still has questions (map frame).
        std::vector<Eigen::Vector2f> frontiers() const;
        /// WEAKLY-HELD MATTER: cells with 1–2 endpoint returns (suspected, unconfirmed) or with
        /// returns that grazing passes still contest. Thin interior walls live or die here — they
        /// are confirmed only if something goes and LOOKS at them frontally, so they are epistemic
        /// targets in their own right, not merely map state.
        std::vector<Eigen::Vector2f> weak_matter() const;
        /// Connected free component of the grid containing `seed_map` (dilated 4-conn flood: a free
        /// cell whose 8-neighbourhood holds matter is wall surface, not passage). Empty when the
        /// grid is not ready or no floodable seed exists nearby. Used by re_derive() and by the
        /// stub discriminator in try_splice.
        std::vector<char> free_component(const Eigen::Vector2f& seed_map) const;
        /// Description length of one polygon edge in nats (Params doc, "PRICED BY CODE LENGTH"):
        /// class + offset at the grid's resolution over the sensed span; an off-class edge names
        /// its angle too. The one number every order jump, wrap and down-jump is priced in.
        float edge_code_nats(bool manhattan_class) const;
        /// Global re-derivation: trace the free region's contour, snap its runs to walls or candidates,
        /// and adopt the cycle when the configured adoption judge accepts it. Returns true if swapped.
        bool re_derive(const Eigen::Vector2f& robot_map);

        // THE MODEL: wall ids in cyclic CCW order. A wall may appear twice (a notch splits its host
        // line into two runs). The polygon is these edges intersected in order; there is no other
        // topology state — no votes, no walk. Public so the harness can wound it.
        std::vector<std::uint64_t> order;

        /// Model-first initialisation: a CCW quad (the scan's OBB) — the prior on room shape and
        /// size. θ₀ is born from it; everything after is refinement plus splice jumps.
        void initialize_rect(const std::vector<Eigen::Vector2f>& rect_ccw);

        /// The per-frame pipeline: existence first (step-back), then segment↔edge association
        /// (many-to-one, Mahalanobis+PDA), candidate accumulation, qualified candidates proposing
        /// splices. `pose`/`pose_cov` is the slot's CURRENT estimate; weights empty ⇒ ones.
        FrameResult observe(const wallseg::Result& seg, const std::vector<Eigen::Vector2f>& pts_robot,
                            const Eigen::VectorXf& weights, const Eigen::Vector3f& pose,
                            const Eigen::Matrix3f& pose_cov, std::int64_t timestamp_ms);

        /// Fuse edges that have become statistically indistinguishable. Returns how many.
        int merge_indistinguishable();

        /// The model's polygon: the ordered edges intersected. Never throws.
        Polygon build_polygon() const;
        /// build_polygon() with `extra` (φ, d) information added to each wall first, on a COPY. The agent passes
        /// the live window's information: carried `information` holds only DROPPED slots, so a parked robot —
        /// whose window never slides — never published a fully visible room.
        Polygon build_polygon_with(const std::unordered_map<std::uint64_t, Eigen::Matrix2f>& extra) const;
        Polygon build_from(const std::vector<std::uint64_t>& ord) const;

        /// One-shot gauge change: p' = R(−rot)·(p − c). Transforms every edge, candidate and θ₀.
        void reanchor(const Eigen::Vector2f& c, float rot);

        const WallLandmark* find(std::uint64_t id) const;
        WallLandmark*       find(std::uint64_t id);
        int index_of(std::uint64_t id) const;

        struct ClassChoice { int k = -1; float eps = 0.f; float cost = 0.f; };
        ClassChoice classify(float phi) const;

        /// `model_sigma` is Params::corner_model_sigma — the irreducible floor above. It is
        /// DEFAULTED rather than required so the explorer's own σ-ratio prediction, which
        /// calls this to price a look, saturates on the same floor the published corner does.
        /// An explorer that believes σ can reach zero keeps driving after looking has stopped
        /// paying.
        static Corner intersect_walls(const WallLandmark& a, const WallLandmark& b, bool inferred,
                                      float model_sigma = 0.02f);

        /// Segment (robot frame) → map-frame (φ, d) and the 2×3 Jacobian w.r.t. the pose.
        static void to_map(float phi_r, float d_r, const Eigen::Vector3f& pose,
                           float& phi_m, float& d_m, Eigen::Matrix<float, 2, 3>& H);

    private:
        std::uint64_t next_id_ = 1;
        /// A qualified candidate becomes a JUMP: a notch on a host edge, or a corner cut with a
        /// neighbour. Committed only if the resulting cycle builds a simple CCW polygon. Returns the
        /// new C edge's index in walls, or −1 (rejected — counted, never silent).
        int  try_splice(const Candidate& c, FrameResult& fr, std::int64_t ts);
        /// SPUR WRAP from the model's own residual: an order wall whose existence-SOLID extent
        /// overshoots its polygon corner into the interior is matter the current topology cannot
        /// explain (a spur's near face rides collinear on a mapped wall, so no candidate ever
        /// exists for it). Wrap the boundary around the evidence: the wall runs on to the end of
        /// its solid bins, a perpendicular tip cap T there, a mirror face M returns —
        /// [.., W, T, M, ..]. Gated on connected free space observed behind the overshoot (the
        /// room provably wraps); a wrong wrap dies by the step-back operator. ≤ 1 per frame.
        int  try_spur_wraps(FrameResult& fr, std::int64_t ts);
        /// DOWN-JUMPS — the symmetric half of order-quantized growth: propose removing order
        /// entries (zero-evidence walls and duplicate rides), accept when the evidence surrendered
        /// (jump_delta plus removed walls' existence-bin nats) is worth less than the refunded
        /// order cost × keep_fraction. Evidence-neutral structure (a pocket over unobserved space)
        /// unfolds; supported structure pays its rent and stays. ≤ 1 per frame.
        int  try_down_jumps(FrameResult& fr, std::int64_t ts);
        /// Is `w` the verified FAR FACE of a wrapped thin wall — an anti-parallel observed twin at
        /// thin separation AND connected-free space observed on w's outward side? (A phantom twin
        /// 0.2 m behind a boundary wall has exterior/unknown there.) Needs comp_cache_ fresh.
        bool mirror_backed(const WallLandmark& w) const;
        /// Honest uncertainty of θ0: the worst class disagreement among CONFIRMED order walls
        /// (≥500 points), or the OBB prior's 15° while nothing is confirmed. The strict-Manhattan
        /// gate and the class cost widen by this, so an unconfirmed tilted θ0 cannot lock out
        /// true walls.
        float theta0_sigma() const;
        /// Evidence a trial polygon newly explains vs the current one, in grid-log-odds nats,
        /// evaluated ONLY over the region where the two interior claims differ (bounding box of
        /// unmatched vertices ± margin). Matter cells the trial releases from the interior count
        /// FOR it; FRESH connected free cells it releases count AGAINST it; stale free (free_ms
        /// before `fresh_ref_ms`) and unknown are silent — a sealed room change must stay payable.
        /// Grid nats the trial explains over the current cycle, where the two disagree. When
        /// `var_out` is given it also returns the VARIANCE of that number: each contested cell is a
        /// two-valued outcome — the cell is really matter with probability sigmoid(l) and really
        /// free otherwise — so its contribution has variance (a−b)²·p(1−p) and the total is their
        /// sum. It needs no new constant: a cell the grid is sure about contributes almost nothing,
        /// an unknown cell contributes its full swing, and a claim spanning many uncertain cells is
        /// correspondingly less trustworthy than the same number of nats over a few certain ones.
        float jump_delta_nats(const Polygon& cur, const Polygon& trial, std::int64_t fresh_ref_ms,
                              float* var_out = nullptr) const;
        /// Remove a dead edge from the order and HEAL the cycle (collapse parallel neighbours).
        void splice_out(std::uint64_t id);
        void heal_order();
        /// A self-crossing cycle is IMPOSSIBLE — persistent crossing is itself decisive refutation of
        /// the weakest edge involved (a wrong commit that beams alone cannot undo: they support it
        /// obliquely from the real walls it was mis-spliced onto). Counts consecutive crossing frames
        /// and removes the least-supported crossing edge after a short persistence.
        // Splice out the weakest edge of a self-crossing cycle after 5 persistent frames; `immediate`
        // skips the persistence (for a copy with no history). Returns true if a wall was removed.
        bool repair_if_crossing(bool immediate = false);
        int  crossing_frames_ = 0;
        /// Robot position (map frame) at the last observe() — the seed of the stub discriminator's
        /// connectivity flood, whose result is cached per frame timestamp.
        Eigen::Vector2f last_pose_xy_ = Eigen::Vector2f::Zero();
        std::vector<char> comp_cache_;
        std::int64_t comp_cache_ts_ = -1;
        WallLandmark make_wall(float phi, float d, const Eigen::Matrix2f& info, float exist_seed,
                               std::int64_t ts);
        /// Give NEW (extent-less) edges their extent from the polygon they now bound.
        void seed_extents_from_polygon();
        void reclassify_all();
        void update_existence(const std::vector<Eigen::Vector2f>& pts_robot, const Eigen::Vector3f& pose,
                              FrameResult& fr);
    };
} // namespace rc::wallmap
