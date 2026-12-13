/*
 * door_belief.h  —  AI2 door belief (single wall-anchored panel, on the shared rc::ai engine)
 *
 * A door is a THIN RIGID PANEL that lives IN a wall of the room. So — unlike the chair this file was
 * scaffolded from — the belief does NOT estimate a free 6-DOF pose. The containing wall (a segment of the
 * room polygon) fixes the door's yaw, its lateral off-wall position, and its floor datum; what remains is
 * WHERE along the wall it sits and HOW BIG it is. The belief therefore works in the WALL FRAME:
 *
 *   State θ = [s, w, h]   (3 DOF)
 *     s = along-wall offset of the door's NEAR edge from the wall's near corner O   (localised — broad prior)
 *     w = panel width  (along the wall)                                             (strong prior ~0.70 m)
 *     h = panel height (vertical, base pinned to the floor)                         (strong prior ~2.00 m)
 *
 * The wall frame (near corner O, along-wall unit u, fixed thickness T) is authored by the FITTER each
 * cycle from the room-polygon wall this door is associated to (params_.wall_O / wall_u / thickness). The
 * single primitive is one thin box: centre_room = O + (s + w/2)·u  (xy)  + (floor_z + h/2)·ẑ, oriented by
 * the wall (local x = u along the wall, local y = n across it, local z up), half-extents [w/2, T/2, h/2].
 *
 * ONE panel primitive ⇒ n_prims()=1, responsibilities → [panel, clutter]. There is NO orientation
 * ambiguity (the wall fixes yaw), so the chair's 4-way resolve_orientation / flip accumulator / mode
 * posterior are GONE. Inference is the shared recursive variational-Laplace filter (3×3 Σ). Pure Eigen,
 * no torch, no DSR — unit-testable in isolation (self_test()).
 */

#pragma once
#include <optional>
#include <limits>

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>
#include <Eigen/Dense>

#include "../../common/ai_belief/recursive_laplace.h"
#include "../../common/ai_belief/volatility.h"   // rc::ai::volatility — inferred Q from the class permanence prior (DU1)
#include "../../common/ai_belief/lidar_ray_factor.h"   // rc::LidarRays + lidar_ray_cost
#include "door_geometry.h"      // rc::door:: Aperture / LeafState / LeafPose — the single geometry source
#include "door_wall_support.h"  // rc::door::WallSupport — the aperture lies inside its wall (apply_wall_support)

namespace rc::door { struct LeafChannel; }   // door_leaf_channel.h (it includes this header)

namespace rc
{

struct DoorBeliefState
{
    float s = 0.0f;    // along-wall offset of the door's near edge from the wall corner O (m)
    float w = 0.70f;   // panel width  (m, along the wall)
    float h = 2.00f;   // panel height (m, vertical; base pinned to the floor)
    // ★Task 5b fix round 1: the LEAF PLANE's depth beyond the wall line (m, positive = OUT of the room, i.e. along
    // −across_u, which associate_wall points INTO the room). A per-door state, estimated with s, w, h; see
    // DoorBeliefParams::recess_prior_m for its prior and door::Aperture::depth for who renders it.
    float d = 0.0f;

    Eigen::Matrix<float, 4, 1> vec() const
    { return (Eigen::Matrix<float, 4, 1>() << s, w, h, d).finished(); }
    static DoorBeliefState from_vec(const Eigen::Matrix<float, 4, 1>& v)
    { return {v(0), v(1), v(2), v(3)}; }
};

struct DoorBeliefParams
{
    // ── Wall frame (authored by the fitter from the associated room-polygon wall). The door lies IN this
    //    wall plane; s is measured along u from the near corner O; the panel is T thick across the wall. ──
    Eigen::Vector2f wall_O = {0.0f, 0.0f};   // near corner of the wall (room frame, m)
    Eigen::Vector2f wall_u = {1.0f, 0.0f};   // along-wall unit direction (room frame; MUST be normalised)
    float thickness = 0.05f;                 // panel thickness T (m, across the wall — fixed, not a DOF)
    float floor_z   = 0.0f;                  // room-frame floor: the door base is PINNED here (not a DOF)
    float floor_std = 0.03f;                 // floor-height uncertainty (m) → published z covariance

    // ── Leaf articulation (openable door, M0) ────────────────────────────────────────────────────
    // The hinged panel's opening angle + which aperture edge it hangs from. NOT part of theta (theta is [s, w, h, d]; d, the leaf plane's depth, since Task 5b)
    // and the shared inference engine is untouched. M0 pins phi = 0 (leaf flush in the aperture, so every
    // geometry consumer reduces exactly to the old wall-plane behaviour); phi becomes a fitted DOF in M1
    // and hinge/swing become discrete hypotheses in M2. Authored by DoorFitter::make_belief_params.
    door::LeafState leaf{};

    // Observation model
    float sigma_base_m    = 0.03f;
    float clutter_frac    = 0.10f;
    float clutter_scale_m = 0.12f;

    // ── Priors (seed Σ diagonal). s is the localised DOF (BROAD); w,h are STRONG template priors. Because
    //    the shared engine's prior is TEMPORAL (it pulls each frame toward the PREVIOUS state, not a fixed
    //    template), a strong w/h prior is realised as a tight seed Σ + tiny process noise: Σ_ww/Σ_hh stay
    //    small so the per-frame prior keeps re-anchoring w,h near their seeded 0.70/2.00, and only sustained
    //    consistent evidence moves them. The per-frame common-mode on w,h (below) caps how far any single
    //    mask can push them. No gate — the arbitration is a covariance ratio. ──
    float prior_s_std = 0.60f;   // broad: the fit localises s
    float prior_w_std = 0.06f;   // strong: standard door leaf ≈ 0.70 m
    float prior_h_std = 0.08f;   // strong: standard door leaf ≈ 2.00 m

    // FIXED template anchor: a genuine non-drifting Gaussian prior N(tpl_w,prior_w_std²) / N(tpl_h,prior_h_std²)
    // applied EVERY frame via accumulate_extra. The shared engine's prior is TEMPORAL (it pulls toward the
    // previous state), so w,h have no fixed anchor and a persistently over-/under-segmented mask can slowly
    // random-walk them away from a standard leaf (observed live: w → 1.12 m). This factor pins them to the
    // template — it costs free energy to move w,h, and only sustained, precise evidence pays for it. No gate.
    float tpl_w = 0.70f;
    float tpl_h = 2.00f;

    // Associated wall segment length (m), authored by the fitter. The panel must lie WITHIN its wall, so
    // Length of the associated wall run (informational). s is NOT clamped to it: see apply_constraints.
    float wall_len = 0.0f;

    // ★NO CONSTANT PROCESS NOISE (DU1, owner 2026-12-08; CONCEPT_AGENT_LIFECYCLE.md §4.1, MODEL_HISTORY.md §3). A doorway does
    // not migrate along its wall, resize itself, or re-hang its leaf deeper in the wall — but it is not LOCKED either: a wall is
    // rebuilt now and then. That is the door's PERMANENCE (door.concept.toml [prior.permanence]): moves are a Poisson process of
    // rate move_rate_per_day, each a step v ~ N(0, M) on [s, w, h, d] with M = [move_scale_m², prior_w_std², prior_h_std²,
    // recess prior σ²] (position by the manifest's move scale; the shape DOFs by the class prior — a rebuilt doorway is a
    // different door in the slot, the countable classes' recipe). Q per predict period is INFERRED around q₀ = r·T₀·M by the
    // shared spike-and-slab model (common/ai_belief/volatility.h): precision accumulates while observed, is retained while
    // unobserved, and a real move is read from the data's Bayes factor, not injected as noise.
    // ★WHAT THIS REPLACES. process_std_s here was documented as ZERO ("a doorway does not migrate along its wall"), but
    // DoorFit::make_belief_params set it to AI2ProcessStdM = 0.005 m per update (and w, h to AI2ProcessStdSize = 0.0005): σ_s
    // sat at the (q/i)^¼ floor while observed (13 mm on the synthetic test, for ever) and reached its prior again after
    // minutes unseen. d had Q = 0: the absorbing lock (test_door_volatility (c): a re-hung leaf was never recovered).
    // Defaults = door.concept.toml's values (DoorFit loads the manifest; these are for tests that build a belief by hand).
    float move_rate_per_day = 5.5e-5f;   // [prior.permanence] move_rate_per_day
    float move_scale_m      = 0.5f;      // [prior.permanence] move_scale_m
    float predict_period_s  = 0.1f;      // T₀: the unit an elapsed time is counted in (the countable classes' 10 Hz)
    float volatility_sigma  = 2.0f;      // σ_ω, the engine's value
    float volatility_memory = 0.995f;    // λ per period, the engine's value (⚠ unmeasured there too)

    // Per-frame COMMON-MODE error (shared by all points of a mask → doesn't average out; Woodbury cap in the
    // engine, so N correlated points can't collapse σ). chain_cov_s (pose-chain along-wall var) adds to s.
    float common_mode_s_std  = 0.03f;
    // A mask's WIDTH/HEIGHT carries a large per-frame SHARED error (the segmentation includes/excludes the
    // frame, jamb, or a neighbour consistently across all its points), so a single frame must not be able to
    // out-vote the template anchor. Keep this wide (cap 1/std² BELOW the anchor precision 1/prior_{w,h}_std²)
    // so one over-segmented mask only nudges w,h — the fix for the live w→1.12 m drift. Continuous, no gate.
    float common_mode_wh_std = 0.35f;

    // ★THE LEAF PLANE'S DEPTH IS A STATE OF THE DOOR (Task 5b, D1 + D2; fix round 1). The model used to draw the leaf ON
    // the room polygon's wall line. On both recorded tours the shut DOOR_0 leaf's mask points sit 0.10-0.15 m off that
    // line — on the ROOM side of it (associate_wall's normal points into the room; the camera sat at +2.7 m along it).
    // No DOF of [s, w, h] explains a shared across-wall offset, and Gauss-Newton turned it into motion along whatever DOF
    // had the faintest lever on it: w through −sin φ at φ = 0.03 (tourR2 door_2: w 1.01 → 2.51 m in one frame, 36 σ, then
    // removed for a silhouette 2.5 m wide), s through float noise in the finite-difference Jacobian (tourR1 door_4: a
    // 3.66 m first update that explained none of its own points). The leaf hangs at ONE depth: d is the fourth DOF of
    // the belief, estimated by the same Gauss-Newton as s, w, h, with no constant process noise (a doorway does not move in its
    // wall: DU1 infers its Q around the door's permanence, as for s, w, h); a frame's shared across error is the SAME common mode its s already carries (pose chain + range + motion,
    // plus the leaf angle's lever, common_mode_inv_diag). Every consumer renders the leaf on that plane (Aperture::depth).
    // ★THE PRIOR IS N(0, T²/12 + σ_b²) — GAUSSIAN, UNBOUNDED, CENTRED ON THE LINE — not a [0, T] support, and the data say why.
    //   · Centred on the line: room_concept traces the polygon from FREE SPACE, and at a shut doorway the first thing free
    //     space meets is the leaf, so the line passes through the leaf, not in front of a recess. Measured: tourR1/R2 DOOR_0
    //     −0.10..−0.15 m (room side), the synthetic fixtures ≈ 0. A T/2 mean (the leaf mid-wall behind the face) was tried
    //     and is 2 σ from DOOR_0; started there, the low LiDAR's leaf angle took the offset as a swing (φ 0.20 on a shut
    //     door in test_door_core_fit) before the masks could move d.
    //   · The spread: where in the wall's thickness T the leaf hangs relative to the wall beside it (uniform: T²/12) plus the
    //     polygon's own registration error σ_b (Existence.BoundarySigmaM, 0.10 m) — the same T and σ_b as the wall band.
    //   · Unbounded: d is measured from a line that carries registration error, so no physical bound applies to it; a bounded
    //     parameter would pin at its bound and leave the rest of the offset to the levers again — D1 re-created.
    // Authored by DoorFit::make_belief_params.
    float recess_prior_m   = 0.0f;   // prior mean of d (m)
    float recess_prior_std = 0.0f;   // prior σ of d (m); 0 ⇒ d is pinned at its prior (the pre-5b leaf on the line)

    // Optimiser
    int   gn_iters = 4;
    float fd_eps   = 1e-3f;
};

// One fitted frame's evidence (room-frame points + per-point measurement variance R). chain_cov_s carries
// the SHARED pose-chain + static-range variance the fitter computes for the along-wall position (added to
// the s common-mode). Dimensions (w,h) have no localisation-chain term.
// ★Task D-C review C1: WHERE THE MASK'S SIDES ARE. The ZED mask's support points carry the depth map's range error along the
// viewing ray; from an oblique view that error moves s and the leaf plane d TOGETHER, and the fit slid DOOR_0's aperture
// 0.35-0.4 m along its wall (rtD1i) — the frame channel then read the misplacement as absence and removed a door YOLO was
// detecting. The mask's leftmost / rightmost image COLUMNS are a DEPTH-FREE observation of the outermost parts of the door.
// ★Task D-C round 2: PREDICTED IN THE IMAGE, through the camera that took it. The door's outline — each jamb's visible
// vertical edge from the floor to the head, and the believed leaf's free-edge corners — is projected with the CameraAPI
// pinhole (u = fx·X/Y + cx, cx = width/2 as DSR::CameraAPI stores it: core/door_existence.h camera_project) and its
// extreme columns are compared with the mask's. A pitched or rolled camera, an off-centre door, a door taller than the
// image is high all come out of the projection; fix round 1 took a column as a horizontal bearing through cx and pitch 0.
// The jambs' visible corners stand on the WALL'S ROOM-SIDE FACE — the polygon line moved by the wall's own registered
// offset (DoorFitState::wall_reg.depth, the LiDAR's measurement of where that face is), not on the polygon line itself.
// Censored (NaN) where the mask touches the image border. Variance per side in px²: the per-point position noise at the
// door's range (var, independent between sides) plus the pose chain's error perpendicular to the ray (var_common, one
// error moving both sides together — the midpoint does not average it away).
struct MaskBearings
{
    Eigen::Matrix<float, 3, 4> zed_T_room = Eigen::Matrix<float, 3, 4>::Zero();   // zed ← room (X right, Y forward, Z up)
    float fx = 0.0f, cx = 0.0f;                       // the pinhole's horizontal focal (px) and centre column (px)
    float jamb_depth = 0.0f;                          // the jambs' room-side face, across the wall from the line, INTO the room (m)
    float lo = std::numeric_limits<float>::quiet_NaN(), hi = std::numeric_limits<float>::quiet_NaN();   // mask's left / right column (px)
    float var = 0.0f;                                 // per-side independent variance (px²)
    float var_common = 0.0f;                          // shared by both sides (px²)
};
struct DoorFrame
{
    std::vector<Eigen::Vector3f> points;
    std::vector<float>           R;
    float chain_cov_s = 0.0f;   // along-wall position variance from the pose chain (m²)
    // Task D-C round 2: the same pose chain projected ACROSS the wall — the common mode of d. It used to reuse chain_cov_s
    // (the along projection), which at a head-on view is the small one: the leaf plane's depth then read ±4 mm while two
    // pose epochs of rtD1i put the same leaf 0.30 m apart across the wall.
    float chain_cov_n = 0.0f;
    // ★Task D-C round 2: ONE VIEW, ONE OBSERVATION. The frame's whole information is multiplied by this (its points'
    // R and its common mode are divided by it): the novelty of the view it was taken from against the last credited view
    // (door_view_pool.h's similarity). A parked camera re-reads the same mask with the same pose error every frame; rtD1i
    // counted ~40 frames of one parked view whose pose was 8.7° wrong (room_concept published ~1°) as 40 independent
    // observations, and the aperture s settled 0.46 m off at σ 0.067 (7σ) and never recovered (Σ_ss has no process noise).
    float weight = 1.0f;
    std::optional<MaskBearings> bearings;   // Task D-C: the mask's sides (empty = not measured)
};

class DoorBelief
{
public:
    static constexpr int N = 4;   // [s, w, h, d] — d the leaf plane's depth (Task 5b)
    // ★WHAT THE BELIEF REPORTS is [s, w, h] — the aperture. d is the belief's own nuisance-like state (recess(),
    // recess_sd()). Every consumer of a reported matrix (Σ, the NBV information, the DOF table, the dashboard, the RT
    // covariance) is sized by THIS, never by N: a DOF table sized N indexed the 3×3 Σ at (3,3) and killed the agent live
    // (rtD1g, 2026-10-21, EpistemicPlanner::compute → adequacy_gap_nats).
    static constexpr int kReported = 3;
    using State = DoorBeliefState;
    using Frame = DoorFrame;

    DoorBelief() = default;
    DoorBelief(const DoorBeliefState& s, const DoorBeliefParams& p) : state_(s), params_(p)
    { Sigma_.setZero(); Sigma_.diagonal() = prior_cov_diag(); }

    const DoorBeliefState&             state()      const { return state_; }
    // The posterior over [s, w, h] — what every consumer outside the belief reads (the RT covariance, the planner, the
    // along-wall channel's s); the leaf plane's depth d is the belief's own (covariance_full, recess_sd).
    Eigen::Matrix<float, 3, 3>         covariance() const { return Sigma_.topLeftCorner<3, 3>(); }
    const Eigen::Matrix<float, 4, 4>&  covariance_full() const { return Sigma_; }
    const DoorBeliefParams&            params()     const { return params_; }
    void set_state(const DoorBeliefState& s) { state_ = s; }
    // Task D-C round 2: the along-wall placement's prior σ when the belief is seeded from something better than the birth
    // seed (a remembered place): Σ_ss = sd², s uncorrelated with the rest.
    void set_placement_sd(float sd)
    {
        Sigma_.row(0).setZero(); Sigma_.col(0).setZero();
        Sigma_(0, 0) = std::max(1e-8f, sd * sd);
        sup_L_.setZero(); sup_eta_.setZero();   // the placement prior was reset: no wall-support factor is in Σ any more
    }
    void set_params(const DoorBeliefParams& p) { params_ = p; }
    // Author the wall frame this door is anchored to (the fitter calls this each cycle from the associated
    // room-polygon wall). u is normalised defensively so the SDF's along/across split stays orthonormal.
    void set_wall(const Eigen::Vector2f& O, const Eigen::Vector2f& u, float len = 0.0f)
    {
        params_.wall_O = O;
        const float n = u.norm();
        params_.wall_u = (n > 1e-6f) ? (u / n).eval() : Eigen::Vector2f(1.0f, 0.0f);
        params_.wall_len = std::max(0.0f, len);
    }
    // ★THE APERTURE'S PLANE ON ITS WALL'S LINE (2026-11-12, clean58 door_3; door_fit.cpp refresh_geometry has the model). The
    // frame is moved onto the line through O_line along u_line (u_line within ±π/2 of wall_u: the caller picks the sign): the
    // centre goes to its foot on the line, the frame turns about it, and s is kept (the centre's along position is unchanged, so
    // the along-wall support factor, the registration offset and Σ stay in the coordinates they were built in).
    // THE LEAF'S DEPTH d IS RE-EXPRESSED, NOT CARRIED: d's prior N(0, recess_prior_std²) is a statement RELATIVE TO THE WALL LINE,
    // the rest of what Σ knows about d came from data and is ABSOLUTE. Moving the line by `off` (the centre's across distance)
    // therefore shifts only the data's part: d ← d − off·(1 − Σ_dd/σ_r²) — exact for d's Gaussian marginal (the data mean moves
    // by −off in the new coordinates, the prior does not). A d known only from its prior stays at 0 on the new line; a d pinned by
    // many frames keeps the leaf where it was seen. The data's share 1 − Σ_dd/σ_r² is floored at 0 where ageing (inflate_for_age)
    // has widened Σ_dd past the prior: a numerical domain guard (negative information), not a model cutoff.
    // Returns {off, rotation applied (rad)}.
    // frac (★fix 3): the door's membership of the line's wall (wall_membership). The factor holds with that probability, so the
    // posterior mean of (e, ψ) moves that fraction of the way: the centre by frac·off across, the frame turned by frac·rot (1 = the
    // whole move, as before; 0 = nothing).
    std::pair<float, float> reframe_onto_line(const Eigen::Vector2f& O_line, const Eigen::Vector2f& u_line, float frac = 1.0f)
    {
        const float un = u_line.norm();
        if (not (un > 1e-6f)) return {0.0f, 0.0f};
        const Eigen::Vector2f u = u_line / un;
        const Eigen::Vector2f nrm(-u.y(), u.x());
        const Eigen::Vector2f c = center_xy();
        const float off = nrm.dot(c - O_line);
        const float rot = std::atan2(params_.wall_u.x() * u.y() - params_.wall_u.y() * u.x(), params_.wall_u.dot(u));
        const float fr = std::isfinite(frac) ? std::clamp(frac, 0.0f, 1.0f) : 0.0f;   // a probability
        const Eigen::Vector2f c_new = c - fr * off * nrm;
        const float ca = std::cos(fr * rot), sa = std::sin(fr * rot);
        const Eigen::Vector2f u_new = fr == 1.0f ? u : Eigen::Vector2f(ca * params_.wall_u.x() - sa * params_.wall_u.y(),
                                                                       sa * params_.wall_u.x() + ca * params_.wall_u.y());
        params_.wall_u = u_new;
        params_.wall_O = c_new - (state_.s + 0.5f * state_.w) * u_new;
        const float sr2 = std::max(1e-8f, params_.recess_prior_std * params_.recess_prior_std);
        // the data's share of d (its marginal; s, w, h are along-wall quantities the move does not touch, so they are kept)
        const float data_share = std::max(0.0f, 1.0f - Sigma_(3, 3) / sr2);   // domain guard (see above)
        state_.d -= fr * off * data_share;
        return {fr * off, fr * rot};
    }

    // ── Geometry read-back for the fitter write-back / scene-graph publish ──────────
    // NOTE: center_xy()/yaw() describe the APERTURE — the static hole in the wall. They are what the DSR RT
    // edge, resolve_wall, merge, identity and the room-containment prior key on, precisely because
    // they cannot be dragged by a swinging leaf. For the LEAF's current pose use leaf_pose() below.
    float width()     const { return state_.w; }
    float height()    const { return state_.h; }
    float thickness() const { return params_.thickness; }
    float cz()        const { return params_.floor_z; }                       // pinned floor datum (base)
    float center_z()  const { return params_.floor_z + 0.5f * state_.h; }     // panel centre height
    // Room-frame (x,y) of the APERTURE centre: along the wall by s+w/2 from the near corner O.
    Eigen::Vector2f center_xy() const { return params_.wall_O + (state_.s + 0.5f * state_.w) * params_.wall_u; }
    // Room-frame yaw of the APERTURE = the wall tangent (the aperture's local +x runs along the wall).
    float yaw() const { return std::atan2(params_.wall_u.y(), params_.wall_u.x()); }

    // ── Aperture / leaf geometry (door_geometry.h is the single source of truth) ──────────
    // The aperture at an arbitrary state (the SDF needs this for the finite-difference Jacobian), and at
    // the current one. `leaf` carries the articulation; with phi pinned at 0 the leaf IS the aperture.
    door::Aperture aperture_at(const DoorBeliefState& s) const
    {
        door::Aperture a;
        a.wall_O = params_.wall_O; a.wall_u = params_.wall_u;
        a.s = s.s; a.w = s.w; a.h = s.h;
        a.floor_z = params_.floor_z; a.thickness = params_.thickness;
        a.depth = -s.d;   // d is OUT of the room; across_u points INTO it (associate_wall)
        return a;
    }
    // The leaf plane's depth beyond the wall line (m) and its posterior σ (Task 5b).
    float recess()    const { return state_.d; }
    float recess_sd() const { return std::sqrt(std::max(0.0f, Sigma_(3, 3))); }
    door::Aperture aperture()   const { return aperture_at(state_); }
    door::LeafPose leaf_pose_at(const DoorBeliefState& s) const { return door::leaf_pose(aperture_at(s), params_.leaf); }
    door::LeafPose leaf_pose()  const { return leaf_pose_at(state_); }
    // ★M1: phi is no longer a pinned construction constant. It is estimated per cycle (DoorFitter::
    // estimate_phi) from silhouette agreement, with the robot's OWN actuation command as its prior —
    // so a door the robot asked to be opened is ANTICIPATED rather than experienced as the object
    // disappearing. It stays outside theta: the belief is [s, w, h, d] (d since Task 5b) and the shared inference
    // engine is untouched, exactly as door_geometry.h's header anticipated.
    void  set_leaf_phi(float phi) { params_.leaf.phi = phi; }
    void  set_leaf_hinge(door::HingeSide h) { params_.leaf.hinge = h; }
    void  set_leaf_swing(float swing) { params_.leaf.swing = swing; }   // Task 12 fix D: the MAP swing side (±1)
    // Task 15: fuse a Gaussian observation of the aperture's slide along the wall, innovation `ds` (m, relative to the
    // current s) with variance `var` — a 1-D Kalman update on [s, w, h] through Σ's first column (w and h follow their
    // correlation with s). var ≤ 0 or non-finite ⇒ nothing.
    void  fuse_slide(float ds, float var)
    {
        if (not std::isfinite(ds) or not std::isfinite(var) or not (var > 0.f)) return;
        const float S = Sigma_(0, 0) + var;
        if (not (S > 0.f)) return;
        const Eigen::Matrix<float, N, 1> x0 = state_.vec();
        const Eigen::Matrix<float, N, N> P0 = Sigma_;
        const Eigen::Matrix<float, N, 1> K = Sigma_.col(0) / S;
        state_ = DoorBeliefState::from_vec(state_.vec() + K * ds);
        const Eigen::Matrix<float, N, N> Sn = Sigma_ - K * Sigma_.row(0);
        Sigma_ = 0.5f * (Sn + Sn.transpose());
        // DU1: the volatility weighs this measurement too — an observation of s, innovation ds, variance var
        Eigen::Matrix4d L = Eigen::Matrix4d::Zero(); Eigen::Vector4d eta = Eigen::Vector4d::Zero();
        L(0, 0) = 1.0 / double(var); eta(0) = double(ds) / double(var);
        finish_measurement(x0, P0, L, eta);
    }
    // try96 (door_opening_edges.h): the LiDAR's along-wall measurement observes s PLUS the scan's registration offset b,
    // a state the caller carries (mean `bias`, variance `Pb`, cross-covariance `c` with [s, w, h]). A probabilistic-data-
    // association update of the augmented [s, w, h, b] with H = [1 0 0 1], innovation `nu`, measurement variance `R` and
    // association weight `beta` ∈ [0, 1] (the PDA covariance: shrunk by β·KSKᵀ, re-grown by β(1−β)·Kν²Kᵀ). Writes Σ,
    // the state, and the caller's bias / Pb / c back.
    void  fuse_along_wall(float nu, float R, float beta, float& bias, float& Pb, Eigen::Matrix<float, 4, 1>& c)
    {
        if (not std::isfinite(nu) or not std::isfinite(R) or not (beta > 0.f)) return;
        using MA = Eigen::Matrix<float, N + 1, N + 1>;
        using VA = Eigen::Matrix<float, N + 1, 1>;
        const Eigen::Matrix<float, N, 1> x0 = state_.vec();
        const Eigen::Matrix<float, N, N> P0 = Sigma_;
        MA A = MA::Zero();
        A.topLeftCorner<N, N>() = Sigma_;
        A.block<N, 1>(0, N) = c;
        A.block<1, N>(N, 0) = c.transpose();
        A(N, N) = Pb;
        VA H = VA::Zero(); H(0) = 1.f; H(N) = 1.f;
        const float S = H.dot(A * H) + std::max(0.f, R);
        if (not (S > 0.f)) return;
        const VA K = A * H / S;
        const float bw = std::min(1.f, beta);
        state_ = DoorBeliefState::from_vec(state_.vec() + bw * nu * K.head<N>());
        bias += bw * K(N) * nu;
        MA An = A - bw * S * (K * K.transpose()) + bw * (1.f - bw) * nu * nu * (K * K.transpose());
        An = 0.5f * (An + An.transpose());
        Sigma_ = An.topLeftCorner<N, N>();
        c = An.block<N, 1>(0, N);
        Pb = std::max(0.f, An(N, N));
        // DU1 round 2: the volatility weighs the LiDAR's along-wall evidence JOINTLY with the offset b. z = s + b, and b is
        // correlated with θ (c), so the measurement's factor on θ is the joint's marginal: conditioning b on θ,
        //   E[b | θ] = b̄ + gᵀ(θ − θ̄), g = Σ⁻¹c,   Var[b | θ] = Pb − cᵀΣ⁻¹c,
        // hence z | θ ~ N(z̄ + hᵀ(θ − θ̄), V), h = e_s + g, V = R + Pb − cᵀΣ⁻¹c, and the factor is (β·hhᵀ/V, β·h·ν/V)
        // (β the PDA's association weight as a power likelihood). Marginalising b at its prior instead (the round-0 form, V = R +
        // Pb, h = e_s) ignored that part of the innovation is b's, already shared with θ through c.
        // ⚑ Second-order caveats (DU1 round 3 review): (i) h = e_s + Σ⁻¹c is derived under the "stayed" prior; the volatility
        //   window reuses this factor in its "moved at j" branches, whose θ–b relation (c) differs after a move. (ii) The PDA's
        //   β(1 − β)ν² spread term (re-grown above) is outside the factor: the factor is the power-likelihood approximation.
        {
            const Eigen::Matrix4d Sd = P0.cast<double>();
            const Eigen::Vector4d cd = A.block<N, 1>(0, N).cast<double>();
            const Eigen::LDLT<Eigen::Matrix4d> ldlt(Sd);
            const Eigen::Vector4d g = (ldlt.info() == Eigen::Success) ? Eigen::Vector4d(ldlt.solve(cd)) : Eigen::Vector4d::Zero();
            const double V = double(std::max(0.f, R)) + std::max(0.0, double(A(N, N)) - cd.dot(g));
            if (V > 0.0 and g.allFinite())
            {
                Eigen::Vector4d h = g; h(0) += 1.0;
                const Eigen::Matrix4d L = double(bw) * h * h.transpose() / V;
                const Eigen::Vector4d eta = double(bw) * h * double(nu) / V;
                finish_measurement(x0, P0, L, eta);
            }
        }
    }

    // ★THE APERTURE LIES INSIDE ITS WALL (2026-11-11, clean50 door_3; door_wall_support.h has the model). A STATIC prior factor
    // P(s, w | wall) ∝ Φ((s − a)/σ)·Φ((b − s − w)/σ), carried as a Laplace factor and REPLACED each call, never accumulated (a
    // prior entered per cycle is a fake sensor): the factor entered last time is taken out of the posterior in information form
    // (Λ −= H_old, η −= η_old — exact for every additive update since, which all of this belief's updates are), the new one is
    // put in at the joint MAP (Newton on a log-concave objective), and what was put in is banked for the next call. An inactive
    // support (no polygon, a proto room's frontier) only takes the old factor out. When the along-wall registration offset b is
    // carried (Pb > 0), the replacement runs on the augmented [s, w, h, d, b] so b and its cross-covariance c move with s.
    // A door deep inside its wall gets a factor ≈ 0 (log Φ → 0): its mean and Σ are unchanged to float round-off.
    // Returns the support's log value at the new mean (diagnostic).
    // member (★fix 3, owner 12-13): the door's membership of the wall that gives ws (wall_membership). The factor now in the belief is
    // the new support tempered by it, plus the OLD factor (the along-wall posterior it last left) carried at 1 − member: as the
    // membership falls the along-wall coordinate keeps the information it had instead of coming loose (tourDM door_24's runaway).
    // member = 1 is the replacement it always was; an inactive ws at member 1 takes the factor out.
    float apply_wall_support(const rc::door::WallSupport& ws, float* bias = nullptr, float* Pb = nullptr,
                             Eigen::Matrix<float, 4, 1>* c = nullptr, float member = 1.0f)
    {
        const double om = std::isfinite(member) ? std::clamp(static_cast<double>(member), 0.0, 1.0) : 0.0;   // a probability
        using MX = Eigen::MatrixXd;
        using VX = Eigen::VectorXd;
        const bool had = not sup_L_.isZero(0.0) or not sup_eta_.isZero(0.0);
        if (not ws.active() and not had)
            return 0.0f;   // nothing entered, nothing to enter: the belief is untouched, bit for bit
        const bool aug = bias != nullptr and Pb != nullptr and c != nullptr and *Pb > 0.f;
        const int n = aug ? N + 1 : N;
        MX A = MX::Zero(n, n);
        A.topLeftCorner(N, N) = Sigma_.cast<double>();
        VX x(n);
        x.head(N) = state_.vec().cast<double>();
        if (aug)
        {
            A.block(0, N, N, 1) = c->cast<double>();
            A.block(N, 0, 1, N) = c->transpose().cast<double>();
            A(N, N) = *Pb;
            x(N) = *bias;
        }
        Eigen::LLT<MX> llA(A);
        if (llA.info() != Eigen::Success)
            return 0.0f;   // Σ not a covariance (a numerical domain guard): leave the belief as it is
        MX Lam = llA.solve(MX::Identity(n, n));
        VX eta = Lam * x;
        // take the old factor out (the data-only posterior)
        MX Lam_d = Lam;
        VX eta_d = eta;
        Lam_d.topLeftCorner(N, N) -= sup_L_;
        eta_d.head(N) -= sup_eta_;
        Eigen::LLT<MX> llD(Lam_d);
        if (llD.info() != Eigen::Success)
        {   // the old factor is no longer separable from the data (round-off after many updates): treat it as absorbed
            Lam_d = Lam; eta_d = eta; llD.compute(Lam_d);
        }
        // the old factor's carried share (1 − member) goes back in with the data
        const MX L_old = sup_L_;
        const VX e_old = sup_eta_;
        Lam_d.topLeftCorner(N, N) += (1.0 - om) * L_old;
        eta_d.head(N) += (1.0 - om) * e_old;
        if (om < 1.0) llD.compute(Lam_d);
        const VX m_d = llD.solve(eta_d);
        // the new factor, tempered by member, at the joint MAP of  −½ (x − m_d)ᵀ Λ_d (x − m_d) + member·f(s, w)
        VX xm = m_d;
        const auto objective = [&](const VX& v)
        {
            const VX d = v - m_d;
            return -0.5 * d.dot(Lam_d * d) + om * rc::door::eval_wall_support(v(0), v(1), ws).f;
        };
        for (int it = 0; it < 40 and ws.active() and om > 0.0; ++it)
        {
            const auto e = rc::door::eval_wall_support(xm(0), xm(1), ws);
            VX g = -(Lam_d * (xm - m_d));
            g(0) += om * e.gs; g(1) += om * e.gw;
            MX H = Lam_d;
            H(0, 0) += om * e.hss; H(0, 1) += om * e.hsw; H(1, 0) += om * e.hsw; H(1, 1) += om * e.hww;
            VX step = H.llt().solve(g);
            if (not step.allFinite()) break;
            // backtracking on the (concave) objective: Newton's full step can overshoot where log Φ bends
            const double f0 = objective(xm);
            double t = 1.0;
            while (t > 1e-6 and objective(xm + t * step) < f0) t *= 0.5;
            xm += t * step;
            if (t * step.norm() < 1e-10) break;
        }
        const auto e = rc::door::eval_wall_support(xm(0), xm(1), ws);
        Eigen::Matrix4d Hf = Eigen::Matrix4d::Zero();
        if (ws.active()) { Hf(0, 0) = om * e.hss; Hf(0, 1) = Hf(1, 0) = om * e.hsw; Hf(1, 1) = om * e.hww; }
        MX Lam_p = Lam_d;
        Lam_p.topLeftCorner(N, N) += Hf;
        Eigen::LLT<MX> llP(Lam_p);
        if (llP.info() != Eigen::Success)
            return 0.0f;
        MX Ap = llP.solve(MX::Identity(n, n));
        Ap = 0.5 * (Ap + Ap.transpose());
        if (not Ap.allFinite() or not xm.allFinite())
            return 0.0f;
        const VX eta_f = Lam_p * xm - eta_d;   // the new factor's information vector (its b entry is 0 at the MAP)
        const bool any = ws.active() and om > 0.0;
        sup_L_ = Hf + (1.0 - om) * Eigen::Matrix4d(L_old);
        sup_eta_ = (any ? Eigen::Vector4d(eta_f.head(N)) : Eigen::Vector4d::Zero()) + (1.0 - om) * Eigen::Vector4d(e_old);
        DoorBeliefState st = DoorBeliefState::from_vec(xm.head(N).cast<float>());
        apply_constraints(st);
        state_ = st;
        Sigma_ = Ap.topLeftCorner(N, N).cast<float>();
        if (aug)
        {
            *c = Ap.block(0, N, N, 1).cast<float>();
            *Pb = static_cast<float>(std::max(0.0, Ap(N, N)));
            *bias = static_cast<float>(xm(N));
        }
        return static_cast<float>(om * e.f);
    }

    // ★try96: THE MASK SEES THE SAME REGISTRATION OFFSET. Camera and LiDAR are registered to the room by ONE pose, so a mask
    // frame observes s + b exactly as the LiDAR's opening does (door_opening_edges.h). This runs the engine's update (the
    // GN-Laplace mask fit, unchanged) and then re-expresses what it learned — its information J = Σ₁⁻¹ − Σ₀⁻¹ and the
    // matching information vector — as a measurement of [s + b, w, h] on the augmented [s, w, h, b], so b, its variance Pb
    // and its cross-covariance c with [s, w, h] are updated with it. Without this a persistent mask-vs-LiDAR conflict (a
    // wrong leaf model, which is not a pose error) would be absorbed into b and the LiDAR would lose every argument to the
    // mask (test_door_phi_stability (g)). The caller removes the pose chain from the frame's common mode: b carries it.
    float update_sharing_offset(const DoorFrame& frame, float& bias, float& Pb, Eigen::Matrix<float, 4, 1>& c)
    {
        using MN = Eigen::Matrix<float, N, N>;
        using MA = Eigen::Matrix<float, N + 1, N + 1>;
        using VA = Eigen::Matrix<float, N + 1, 1>;
        const Eigen::Matrix<float, N, 1> x0 = state_.vec();
        MN Sp = Sigma_;
        if ((Sp.array() == 0.0f).all()) Sp.diagonal() = prior_cov_diag();   // exactly unseeded (as ai::predict)
        Sp.diagonal() += process_noise_diag();                 // the engine's own predict step (F = I)
        const float e = update_core(frame);
        if (not (Pb > 1e-10f)) { finish_update(x0, Sp); return e; }   // no offset to share: the engine's result stands
        const MN L1 = Sigma_.inverse(), L0 = Sp.inverse();
        MN J = L1 - L0;
        J = 0.5f * (J + J.transpose());
        const Eigen::Matrix<float, N, 1> g = L1 * state_.vec() - L0 * x0;
        for (int i = 0; i < N; ++i)
        {
            const float lim = 0.99f * std::sqrt(std::max(0.f, Sp(i, i) * Pb));
            c(i) = std::clamp(c(i), -lim, lim);
        }
        MA A = MA::Zero();
        A.topLeftCorner<N, N>() = Sp;
        A.block<N, 1>(0, N) = c;
        A.block<1, N>(N, 0) = c.transpose();
        A(N, N) = Pb;
        // the mask measures [s + b, w, h, d]: H is the identity on [s, w, h, d] with b added to s
        Eigen::Matrix<float, N, N + 1> H = Eigen::Matrix<float, N, N + 1>::Zero();
        H.leftCols<N>().setIdentity(); H(0, N) = 1.f;
        const MA Lam = A.inverse();
        VA xa; xa << x0, bias;
        const MA Lam1 = Lam + H.transpose() * J * H;
        const VA eta1 = Lam * xa + H.transpose() * g;
        MA A1 = Lam1.inverse();
        if (not A1.allFinite()) { finish_update(x0, Sp); return e; }
        A1 = 0.5f * (A1 + A1.transpose());
        const VA x1 = A1 * eta1;
        if (not x1.allFinite()) { finish_update(x0, Sp); return e; }
        DoorBeliefState st = DoorBeliefState::from_vec(x1.head<N>());
        apply_constraints(st);
        state_ = st;
        Sigma_ = A1.topLeftCorner<N, N>();
        c = A1.block<N, 1>(0, N);
        Pb = std::max(0.f, A1(N, N));
        bias = x1(N);
        finish_update(x0, Sp);   // the volatility learns from the [s, w, h, d] marginal (b integrated out)
        return e;
    }

    // ── THE HINGE BRANCH: free energy as a function of the leaf angle alone ──────────────────────
    // ★THIS IS THE SAME MINIMISATION THE AGENT ALREADY DOES, RESTRICTED TO ONE COORDINATE. Nothing new
    // is being introduced: the model has a hinge, phi is the coordinate of that hinge, and this is the
    // surface term of the same free energy evaluated along it with [s, w, h] held. The aperture is a
    // hole in a wall and cannot move, so holding it is not an approximation — it is the statement that
    // only one thing in this object is articulated.
    // ★AND IT IS THE CURE FOR THE DEGENERACY, structurally. `s` and phi explain the same observations:
    // the fit slides the aperture along the wall to keep a swung leaf on the mask (measured r = -1.000,
    // 34 cm of slide against 41 deg of swing). Optimising them jointly lets the pair wander that valley;
    // optimising phi with `s` held leaves the swing nowhere to go but into the parameter that swings.
    // Returns 0.5 * SUM d^2 / (sigma^2 + R_i) — the Gaussian surface term, in nats, comparable across
    // angles for the SAME frame. Points are room-frame; `R` is per-point measurement variance.
    // ⚠It can only answer about points the leaf could explain. A cloud with nothing on the leaf yields a
    // flat curve, which is the honest output of a measurement that was not taken — not a vote for phi = 0.
    [[nodiscard]] float phi_free_energy(const DoorFrame& f, float phi) const;

    // ★THE RAY VERSION, AND IT IS THE ONE THAT CAN SEE A DOORWAY. An aperture is a HOLE: a closed leaf
    // stops the ray at the wall plane; an open one lets it fly through into the next room. That is a fact
    // about WHERE RAYS STOP, including the ones that do not, and no cost built from return points can
    // express it — the through-rays' endpoints are in the next room, so a point-based selection discards
    // exactly the evidence that distinguishes open from closed. Uses the sensor ORIGIN, which a point
    // cloud does not carry.
    [[nodiscard]] float phi_ray_free_energy(const rc::ai::LidarRays& rays, float phi) const;

    // ── THE MEASUREMENT BEFORE THE MODEL CHANGE ──────────────────────────────────────────────────
    // ★HOW MANY OF THESE RAYS DOES THE MODEL ACTUALLY EXPLAIN, at a given angle? With a leaf-only model
    // a CLOSED door should already be decisive: nearly every ray in the aperture column should stop ON
    // the leaf, giving a large free-energy gap against any open hypothesis. Measured 2026-09-13 it was
    // flat instead — which means the selected rays are NOT stopping on the modelled leaf, and that is a
    // selection or geometry fault that no change to the likelihood can repair. Suspects, unverified: the
    // bpearl is a DOWNWARD DOME (ROBOT_GEOMETRY.md), so most of its rays toward a door 2-3 m away may hit
    // the floor first; the aperture's s or floor_z may be out by more than sigma; the real doorway may
    // have a step. `helios`, the plane that sees the leaf at mid-height where the lever arm from the
    // hinge is the full width, is not used for phi at all.
    // ★`mean_signed` says WHERE they stop instead: negative ⇒ the return is SHORTER than the model
    // predicts (something in front — floor, step, frame), positive ⇒ the ray flew PAST the leaf. Those
    // are different faults with different fixes, and a count alone cannot tell them apart.
    struct RayExplain { int n_hit = 0; int n_explained = 0; float mean_signed_m = 0.0f; };
    [[nodiscard]] RayExplain phi_ray_explain(const rc::ai::LidarRays& rays, float phi, float tol_m) const;
    [[nodiscard]] std::vector<std::pair<float, float>>
    phi_ray_likelihood(const rc::ai::LidarRays& rays, float phi_min, float phi_max, int nstep) const;

    // ── THE FULL-FIELD RESPONSE (2026-09-16) — what phi_ray_likelihood could not do ───────────────
    // ★THE BEAM MODEL ABOVE CANNOT SEE AN OPEN DOOR, and this is a property of the MODEL, not a tuning
    // fault. Its only surface is the leaf (n_prims()==1, there is no wall). So a ray crossing an open
    // doorway scores w_u*U under "open" (no predicted surface) and w_u*U under "shut" as well once the
    // return lands beyond the predicted leaf — identical terms, hence a FLAT curve. Measured live
    // 2026-09-16 with the door standing open and the robot in the doorway: cv = 0.038 across 25
    // hypotheses (1/25 is exactly flat) and w_sdf = 0.0393, inside the 0.038..0.047 band the synthetic
    // predicted. phi then carried nothing but our own actuation command.
    //
    // The cure is to model the FIELD the sensor actually reports — every ray in the doorway, whether it
    // stops or flies through — against a wall WITH AN OPENING plus the leaf:
    //   · ray meets a modelled surface at t : (1 - w_u - eps) N(rho; t, sigma) + w_u U[0,t) + eps U(t,cap]
    //   · ray leaves through the opening    : (1 - w_u) U(t_ap, cap] + w_u U[0, t_ap)
    // Now "shut" PREDICTS a return at the leaf and is REFUTED by a ray that flew 2 m past it, which the
    // leaf-only model had no way to express.
    //
    // ★SUMMED, NOT AVERAGED — and that is only safe WITH the nuisance below. Summing is what lets
    // evidence accumulate (the per-ray mean is why sigma_phi GREW from 0.199 to 0.647 rad as the ray
    // count rose 71 -> 918: inert rays diluted the informative ones, so more evidence FLATTENED the
    // curve). But a sum turns any unmodelled structure into certainty: the synthetic picked the wrong
    // angle by 38 nats until the nuisance was added.
    //
    // ★THE NUISANCE IS MEASURED, NOT ASSUMED. The live residual against the modelled leaf is a tight
    // +0.112 m (n=618 shut-consistent rows, sd 0.031, p25..p95 = +0.110..+0.118) — the returns stop
    // ~11 cm NEARER than the model, consistent with a leaf modelled 5 cm thick sitting mid-wall in a
    // ~22 cm wall. The prototype's {0, 3, 6} cm grid could not reach it. `depth` spans that offset and
    // is marginalised out; `lat` does the same for the aperture's along-wall placement.
    struct FieldNuisance
    {
        float depth_lo = -0.20f, depth_hi = 0.20f;   // wall/leaf offset across the wall (m)
        int   depth_n  = 9;
        float lat_lo   = -0.06f, lat_hi   = 0.06f;   // aperture placement along the wall (m)
        int   lat_n    = 3;
        float w_unexp  = 0.10f;   // P(return short of the model: a person, clutter, the frame)
        float eps_beyond = 0.03f; // P(return beyond it: a miss, a reflective surface)
        int   max_rays = 400;     // stride-subsampled; cost is nstep * depth_n * lat_n * rays
        float ray_icc  = -1.0f;   // phi_field_loglik only: < 0 ⇒ derived from the nuisance grid (see there)
        // phi_field_loglik only: the PRIOR over the slide — N(0, lat_sigma²), the aperture placement's own posterior
        // width. <= 0 ⇒ uniform over the grid (the old behaviour). Uniform let a SHUT leaf slide half a door-width onto
        // the solid wall beside the doorway and explain it perfectly (try44: every phi collapse had lat = -0.55 m).
        float lat_sigma = -1.0f;
        // phi_field_loglik only (Task 11): ALSO score the leaf hung from the OTHER jamb (FieldResult::loglik_other).
        // The hinge is a discrete hidden variable of the generative model, not a config fact: DOOR_1's real hinge is
        // on the jamb the config pin (Near) does not name, and with only one hinge in the model the open leaf could be
        // explained only by sliding the aperture one width along the wall (try69: 0.88 m) or by over-swinging it
        // (118 deg for a leaf at 90). The two hypotheses share the frame's nuisances and its tempering.
        bool other_hinge = false;
        // phi_field_loglik only (Task 20): ALSO score the leaf swung to the OTHER side of the wall (FieldResult::loglik_swing,
        // and loglik_both with other_hinge). The swing is a discrete hidden variable exactly as the hinge is: DOOR_1 opens
        // into room_1 while the config pin (Openable.SwingDir) put it into room_2, and with one swing in the model an open
        // leaf on the far side can only be "explained" by over-swinging it behind the wall (room_1: 117 deg for 90) or by a
        // half-shut leaf (try87 room_2: 60 deg, P(passable) 0 for an open door ⇒ `open` re-offered and timed out 22 times).
        bool other_swing = false;
        // ★ THE ROOM THE SENSOR IS IN IS PART OF THE SCENE (try97, 2026-10-19). Vertical wall segments (room frame, from
        //   the floor up) — the room polygon's edges other than the door's own wall (rc::door::room_walls_beside) — are a
        //   modelled surface under EVERY leaf hypothesis: a return on them is the wall's, so a leaf swung toward the sensor
        //   is credited only with returns the room cannot explain, and is refuted by any ray that flew past where it would
        //   stand. Before this the field had no background structure, so returns short of the doorway plane were DROPPED by
        //   the selection (select_doorway_rays, 2026-10-18: the corridor wall beside DOOR_1 read as a leaf at 97° on a shut
        //   door) — which blinded the model to every leaf on the sensor's side and biased the swing AWAY from the observer
        //   (try97: +2309 nats for the wrong swing from room_1, carried to room_2, phi 73°/49° for a leaf at 90°).
        //   Empty ⇒ no background (the field as before, used by the synthetic harnesses).
        std::vector<std::array<Eigen::Vector2f, 2>> room_walls;
        // phi_field_loglik only (Task D-C, rtD1i door_5): ★THE ROOM'S WALLS ARE PLACED WITH THE SAME UNCERTAINTY AS THE
        //   DOOR'S OWN WALL. Each room wall carries a per-frame offset along its normal, a COMMON MODE shared by every return
        //   on it, prior N(0, room_wall_sigma²) — the room polygon's face uncertainty (Existence.BoundarySigmaM, the σ the
        //   wall-band prior already reads) — marginalised on the door wall's own depth grid [depth_lo, depth_hi] × depth_n.
        //   Before this the door's leaf had two placement nuisances (depth, slide) and the room walls had none: a partition
        //   wall 2.7 cm off its polygon edge, seen from the far side of a SHUT DOOR_0 with the doorway itself occluded, was
        //   fitted better by a leaf at 90° slid 0.17 m onto that wall than by the wall it is (17-35 rays, +2..+10 nats a
        //   frame ⇒ phi 0.18 → 1.55 in 0.8 s, then the image channels refuted the "open" leaf: L +4 → −4). One side was
        //   scored at its optimum. <= 0 ⇒ rigid room walls (the old field, exactly).
        float room_wall_sigma = 0.0f;
        // phi_field_loglik only (Task D-C): ★THE APERTURE LIES ON ITS OWN WALL. The along-wall extent [wall_seg_lo,
        //   wall_seg_hi] (m from Aperture::wall_O along wall_u) of the polygon edge(s) the doorway is cut in, placed with the
        //   same polygon-face σ (room_wall_sigma). The slide's prior gains log Φ((s+lat − lo)/σ) + log Φ((hi − s−lat−w)/σ):
        //   an aperture slid past the end of its wall — into the perpendicular wall at that corner — is improbable in
        //   proportion to how far past it is. rtD1i door_5: the 90° leaf won by sliding the aperture +0.20 m (3.3σ of the
        //   placement) until the leaf lay on the partition wall that meets DOOR_0's wall 7 cm from its jamb, i.e. with the
        //   hinge 0.2 m inside that partition. Non-finite ⇒ unbounded (the old prior).
        float wall_seg_lo = std::numeric_limits<float>::quiet_NaN(), wall_seg_hi = std::numeric_limits<float>::quiet_NaN();
        // phi_field_loglik only (DR1, toiletpilot1_D01 door_16): ★THE LEAF PLANE'S DEPTH d IS A NUISANCE OF THE LEAF ANGLE, NOT A
        //   GIVEN. d is a state of the belief with a posterior (recess(), recess_sd()); the field used to score every angle at its
        //   point estimate d̂, and its depth axis moved the wall WITH the leaf, so the wall's own returns pinned it. A shut leaf that
        //   hangs 0.215 m beyond the wall line (Webots' Door PROTO seen from the face it does not sit on) under a prior d̂ = 0 left one
        //   way to put a leaf where the returns are: open it (phi 0.44-0.61 rad, σ 0.003, on a shut DOOR_2). The masks, fitted under
        //   that open leaf, then pulled d̂ the wrong way and the two conditionals held each other. > 0 (the posterior σ of d, m): the
        //   depth cells are the leaf's offset ν from d̂, and the wall moves with it only as far as its OWN uncertainty lets it:
        //   leaf = wall + d, wall ~ N(0, wall_depth_sd²), d ~ N(d̂, leaf_depth_sd²) ⇒ ν ~ N(0, σ_d² + σ_w²) and E[wall | ν] = k·ν,
        //   k = σ_w² / (σ_w² + σ_d²) (the wall's conditional spread given ν, σ_w²σ_d²/(σ_w²+σ_d²) ≤ min of the two, is not
        //   marginalised: one axis, not two). σ_w → 0 (a wall registered by the sweep): the leaf moves alone; σ_w ≫ σ_d (a wall
        //   whose place is unknown): wall and leaf move together, the old common mode. No switch between them.
        //   leaf_depth_sd 0: the common wall + leaf offset, uniform (the old field, exactly).
        float leaf_depth_sd = 0.0f;
        float wall_depth_sd = 0.0f;   // σ_w (m): the door's wall's offset uncertainty in the sweep's frame (with leaf_depth_sd > 0)
        // phi_field_loglik only, TESTS ONLY (PF3): the reference evaluation — every ray slab-tested against every leaf cell and
        //   every room wall's offset marginal recomputed per (hypothesis, cell), i.e. without the two exact shortcuts (the reach
        //   prefilter with its regrouped sum, and the per-cell wall-marginal cache). tests/test_door_phi_field_reach.cpp holds the two
        //   equal: the per-ray counts bit for bit, the curves up to the order of the double additions. Kept (review M3) because
        //   two checks need the reference path: that test (which also reads FieldResult::n_reach_violations, computed only
        //   here) and tools/pf3_replay_identity.sh (door_replay --phi-exhaustive, DoorConfig::replay_phi_exhaustive).
        bool exhaustive_leaf = false;
    };
    [[nodiscard]] std::vector<std::pair<float, float>>
    phi_field_likelihood(const rc::ai::LidarRays& rays, float phi_min, float phi_max, int nstep,
                         const FieldNuisance& nz) const;

    // ── THE SAME FIELD MODEL, TEMPERED BY WHAT THE FRAME ACTUALLY OBSERVES (2026-10-13) ───────────
    // ★WHY phi_field_likelihood ALONE FLIPPED THE CROSS AFFORDANCE. Its per-ray log densities are SUMMED
    // over every selected ray as if each were an independent observation. They are not: every ray in a
    // doorway shares the same structural model error (the aperture's placement, the wall's thickness,
    // the reveal and casing the model does not have), so a misfit common to all of them is counted
    // hundreds of times. Live (try36-try40, the crossed door carried into room_2 with its leaf at ~95 deg
    // OUT of that room) the curve came out as a DELTA every frame — dbg_phi_cv = 4.90 = sqrt(24), all of
    // the weight on ONE of 25 hypotheses — on a viewpoint-dependent angle, so P(passable) went 1 -> 0 -> 1.
    // Two changes, both in the generative model:
    //  1. ★THE APERTURE'S PLACEMENT IS A NUISANCE OVER ITS HONEST SUPPORT, NOT +-6 cm. The carried mirror
    //     sat 0.23-0.40 m along the wall from the real doorway (actuator log, "nearest by place", every
    //     room_2 request). With +-6 cm the model had NO hypothesis that fits the frame, so whichever
    //     angle best covered the real wall inside the misplaced opening won by hundreds of nats. The
    //     caller now sets lat_lo/lat_hi to +-w/2 (a doorway misplaced by more than half its own width is a
    //     different doorway); the jamb rays pin the offset, so a right aperture is unaffected.
    //  2. ★THE FRAME'S EVIDENCE COUNTS WHAT IT DISCRIMINATES, ONCE PER INDEPENDENT ERROR. A ray's density
    //     that does not change with phi (it hits the wall beside the doorway, it cannot reach the leaf under
    //     ANY hypothesis) is no observation of the leaf: n_inf = sum_i (1 - exp(-D_i)), D_i = the spread of
    //     ray i's log density across the phi grid at the MAP nuisance — 0 for a ray no hypothesis can tell
    //     apart, -> 1 for one that separates them by nats. And n_inf rays sharing a common-mode error of
    //     intraclass correlation rho carry n_eff = n_inf / (1 + (n_inf - 1) rho) independent observations
    //     (Kish's design effect; the Woodbury common mode this codebase already uses on mask points). The
    //     joint log-likelihood is raised to beta = n_eff / n_inf before the nuisances are marginalised —
    //     a power likelihood, continuous in both counts, no gate. A frame that sees a sliver of the leaf
    //     carries a sliver of evidence; a frame that sees it whole is decisive, but saturates at 1/rho
    //     observations instead of growing without bound with the ray count.
    //     rho is NOT tuned: the nuisances are marginalised on a GRID, so every ray carries the same
    //     residual offset of up to half a grid step, variance step^2/12 per nuisance axis — the minimum
    //     common mode the model itself guarantees: rho = s_c^2 / (s_c^2 + sigma^2), sigma = range noise.
    //     (FieldNuisance::ray_icc >= 0 overrides it.)
    struct FieldResult
    {
        std::vector<std::pair<float, float>> loglik;   // (phi, tempered log-likelihood), max == 0
        float n_inf    = 0.0f;   // rays that discriminate between angles (soft count)
        float beta     = 1.0f;   // power applied to the joint log-likelihood
        float rho      = 0.0f;   // the intraclass correlation used
        float lat_map  = 0.0f;   // MAP aperture slide along the wall (m) — a placement error, if large
        float depth_map = 0.0f;  // MAP wall/leaf offset across the wall (m)
        int   n_rays   = 0;      // rays scored (after stride subsampling)
        int   n_cells  = 0;      // DU1 diagnostic: nuisance cells scored (depth × slide); 0 when no ray was scored
        int   depth_n  = 0;      // DU1 diagnostic: depth cells (dn) of that grid
        // FieldNuisance::exhaustive_leaf only (tests): (hypothesis, cell, ray) slab hits, and those the PF3 reach bound
        // had excluded — the prefilter is exact iff violations == 0. Both 0 on the production path.
        long  n_reach_hits = 0, n_reach_violations = 0;
        // FieldNuisance::other_hinge only: the same curve with the leaf on the OTHER jamb, on the SAME scale as
        // `loglik` (their joint max is 0, so log Σ exp of each is that hinge's marginal evidence up to one constant).
        // Empty when not asked for; then `loglik` alone has max 0, as before.
        std::vector<std::pair<float, float>> loglik_other;
        // FieldNuisance::other_swing only (Task 20), same scale: the believed hinge with the leaf on the OTHER side of the
        // wall, and (with other_hinge too) both flipped. Empty when not asked for.
        std::vector<std::pair<float, float>> loglik_swing, loglik_both;
        // Task 15: the SLIDE's own evidence — per slide cell (offset from the belief's s, m), the tempered log-likelihood
        // marginalised over the leaf (every angle, both hinges when scored) and the depth, with the slide's prior NOT
        // included. Where the WALL'S HOLE is, from the wall's ends and the beams through it, whatever the leaf is doing.
        std::vector<std::pair<float, double>> lat_loglik;
    };
    [[nodiscard]] FieldResult
    phi_field_loglik(const rc::ai::LidarRays& rays, float phi_min, float phi_max, int nstep,
                     const FieldNuisance& nz) const;

    // Argmin over a grid, plus the whole curve so a consumer can marginalise instead of conditioning on
    // the winner. Weights are exp(-(F - F_min)): a proper likelihood over phi, normalised by the caller.
    [[nodiscard]] std::vector<std::pair<float, float>>
    phi_likelihood(const DoorFrame& f, float phi_min, float phi_max, int nstep) const;
    float leaf_phi() const { return params_.leaf.phi; }
    Eigen::Vector2f leaf_centre_xy() const { return leaf_pose().centre_xy; }
    float           leaf_yaw()       const { return leaf_pose().yaw(); }

    // ── Inference (delegated to the shared engine) ────────────────────────────
    // Every predict (update's own, predict(), inflate_for_age) adds Q over the interval elapse() announced: k = dt / T₀ periods
    // of the INFERRED Q (process_noise_diag). Unannounced (a test, a caller with no clock) ⇒ one period, the countable classes'
    // convention. The interval is consumed by the predict that integrates it.
    float update(const DoorFrame& frame)
    {
        const Eigen::Matrix<float, N, 1> x0 = state_.vec();
        Eigen::Matrix<float, N, N> Sp = Sigma_;
        if ((Sp.array() == 0.0f).all()) Sp.diagonal() = prior_cov_diag();   // exactly unseeded (as ai::predict)
        Sp.diagonal() += process_noise_diag();   // what ai::update's predict will start from (F = I)
        const float e = update_core(frame);
        finish_update(x0, Sp);
        return e;
    }
    void  predict()
    {
        ai::predict<N>(*this, Sigma_, state_, prior_mean_);
        steps_since_update_ += pending_steps();
        pending_k_ = std::numeric_limits<float>::quiet_NaN();
    }
    // Announce the time since the belief's last predict (s; < 0 or NaN = unknown ⇒ one period).
    void  elapse(float dt_s)
    {
        pending_k_ = (dt_s >= 0.0f and params_.predict_period_s > 0.0f) ? dt_s / params_.predict_period_s
                                                                         : std::numeric_limits<float>::quiet_NaN();
    }
    // Age the belief with NO measurement: Σ ← Σ + k·Q, k = dt / T₀, mean held. T₀ = dt_nominal_s when > 0, else the belief's
    // predict_period_s. With the inferred Q a door that was tracked keeps what it earned (test_door_volatility (a)).
    void  inflate_for_age(float dt_s, float dt_nominal_s)
    {
        const float T0 = dt_nominal_s > 1e-6f ? dt_nominal_s : params_.predict_period_s;
        pending_k_ = (dt_s >= 0.0f and T0 > 0.0f) ? dt_s / T0 : std::numeric_limits<float>::quiet_NaN();
        predict();
    }
    // ── The inferred volatility (DU1) ──
    rc::ai::volatility::Hyperprior<N> hyperprior() const;
    Eigen::Matrix<float, N, 1> process_noise_step() const    // Q per predict period: e^ω (q₀ before the first update learns)
    { return vol_.q(hyperprior()).template cast<float>(); }
    Eigen::Matrix<float, N, 1> process_noise_prior() const   // the class q₀ = r·T₀·M
    { return hyperprior().q0().template cast<float>(); }
    Eigen::Matrix<double, N, 1> log_volatility() const { return vol_.log_q(hyperprior()); }
    double last_jump_p() const { return vol_.last_p; }        // P(moved | data) of the last update the volatility learned from
    double last_jump_log_bf() const { return vol_.last_log_bf; }
    // The Fisher information on [s, w, h] that observing `pts` would add, with d MARGINALISED: the Schur complement of the
    // 4×4 information, d regularised by its own current posterior (Σ_dd). Not the raw top-left block — that books, as
    // information on [s, w, h], every lever the view shares with d, which it cannot tell from d (the NBV would overrate
    // exactly the views D1/D2 were made of).
    Eigen::Matrix<float, 3, 3> predicted_information(const std::vector<Eigen::Vector3f>& pts, float R) const
    {
        const Eigen::Matrix<float, N, N> I = ai::predicted_information<N>(*this, state_, pts, R);
        const float prec_d = 1.0f / std::max(1e-12f, Sigma_(3, 3));
        const Eigen::Matrix<float, 3, 1> c = I.block<3, 1>(0, 3);
        return I.topLeftCorner<3, 3>() - (c * c.transpose()) / (I(3, 3) + prec_d);
    }

    // ── Generative-model hooks (engine interface + SDF API) ───────────────────
    // Single thin-box panel SDF in the wall frame, evaluated at room point p for state s. 0 on the surface;
    // >0 outside; <0 inside.
    float sdf_panel(const Eigen::Vector3f& p, const DoorBeliefState& s) const;
    float sdf_prim (const Eigen::Vector3f& p, const DoorBeliefState& s, int prim) const;  // prim==0 → panel
    Eigen::Matrix<float, 4, 1> sdf_jacobian(const Eigen::Vector3f& p, const DoorBeliefState& s, int prim) const;
    std::array<float, 3> responsibilities(const Eigen::Vector3f& p, const DoorBeliefState& s, float R) const;   // [believed leaf, other jamb's leaf, clutter]
    // Fixed template prior on w,h folded into the SAME GN normal equations as the data (engine detects this
    // hook via a C++23 requires). Pulls w→tpl_w, h→tpl_h with precision 1/prior_{w,h}_std² each frame; s is
    // untouched (it carries only the broad temporal prior). This is what makes the strong size prior stick.
    [[nodiscard]] std::pair<float, float> predicted_column_extent(const DoorBeliefState& s, const MaskBearings& mb) const;
    // Task W: the variance (px²) the mask-sides MIDPOINT must carry because a mask is a contiguous PART of the hull, not
    // necessarily all of it — (hull width − mask width)²/12 at the CURRENT mean (uniform position of the part within the
    // hull). 0 when a side is censored / the hull is off the camera. Called once per frame, before the Gauss-Newton loop.
    [[nodiscard]] float hull_mismatch_var(const MaskBearings& mb) const;
    void accumulate_extra(const DoorBeliefState& s, const DoorFrame& frame,
                          Eigen::Matrix<float, 4, 4>& Id, Eigen::Matrix<float, 4, 1>& bd) const;

    // Mean per-point mixture NEGATIVE LOG-LIKELIHOOD of `pts` (includes clutter) — the multi-instance
    // ASSOCIATION evidence. A far / wrong-instance slice (all points → flat clutter) → tiny likelihood →
    // HIGH nll → not claimed (unlike mean_energy, which scores it ~0).
    float association_nll(const std::vector<Eigen::Vector3f>& pts, float R) const;
    // Mean per-point mixture NLL at an ARBITRARY state — the proper likelihood used e.g. by the fitter.
    float mixture_nll(const std::vector<Eigen::Vector3f>& pts, const DoorBeliefState& s, float R) const;
    // Mean per-point data energy (responsibility-weighted SDF), at an ARBITRARY state.
    float mean_energy(const std::vector<Eigen::Vector3f>& pts, const DoorBeliefState& s, float R) const;
    // Mean clutter responsibility over the frame's points (diagnostic; off-model / contamination fraction).
    float clutter_fraction(const std::vector<Eigen::Vector3f>& pts, float R) const;
    // The same share with the LEAF ANGLE MARGINALISED over `phi_curve` (phi rad, unnormalised posterior weight — the
    // DoorFitState::phi_curve estimate_phi leaves): a point is the door's when a leaf at SOME believed angle explains it, each
    // angle at its posterior weight (hinge marginal as clutter_fraction). The question existence asks of a fit is whether a
    // door at this place explains its support, and the leaf's angle is a nuisance of that question: conditioning on the
    // point estimate of a 25° wide posterior turned an angle error into an existence verdict (chat_e2e13 door_22, the
    // existence channel `sup`, door_existence.cpp). A sharp posterior reduces to clutter_fraction at its mode; an empty or
    // weightless curve IS clutter_fraction (no other angle is believed).
    float clutter_fraction_leaf_marginal(const std::vector<Eigen::Vector3f>& pts, float R,
                                         std::span<const std::pair<float, float>> phi_curve) const;

    // ★One-model (spec §3.2, §3.6): the leaf marginalised over ALL FOUR hypotheses of the leaf channel — hinge × swing, each with its
    // OWN phi filter (door_leaf_channel.h LeafChannel::phi), weighted by the hinge and swing beliefs (LeafChannel::hinge/swing llr).
    // clutter_fraction_leaf_marginal above uses ONE swing side (the believed one): a leaf seen side-on whose swing belief is on the
    // wrong side is then all clutter, however sure the phi posterior (chat_e2e18: sup x = 1.00 on an open restored door).
    // `ok` is false when the channel has no phi filter yet (never stepped): the caller falls back to the single-swing marginal.
    struct LeafMixture
    {
        bool   ok = false;
        double mean_log_u = 0.0;     // mean over the points of log( pi_surf * sum_branch w_b sum_k p_k exp(-d^2/2R) + u_clutter )
        double clutter_frac = 1.0;   // mean over the points of u_clutter / (u_surf + u_clutter)
        double p_open = 0.0;         // P(the leaf is not shut) = 1 - sum_branch w_b p_b(phi = 0)
    };
    LeafMixture leaf_mixture(const std::vector<Eigen::Vector3f>& pts, float R, const door::LeafChannel& ch,
                             float phi_max_rad = 2.0944f, double eps_v = 0.03) const;
    /// The share of the aperture the leaf uncovers, E[1 - cos(phi)] under the four-branch leaf posterior: 0 shut, 1 square to the wall (a
    /// leaf at 10 degrees uncovers 1.5 %, not "open"). A continuous openness, so no angle is a threshold; NaN when the channel has no phi
    /// filter yet (the caller then uses its prior).
    [[nodiscard]] double leaf_p_open(const door::LeafChannel& ch, float phi_max_rad = 2.0944f, double eps_v = 0.03) const;
    /// Mean per-point log-likelihood of the points under the four-branch leaf marginal (the leaf cause of a mask); NaN when not ok.
    float leaf_loglik_marginal(const std::vector<Eigen::Vector3f>& pts, float R, const door::LeafChannel& ch,
                               float phi_max_rad = 2.0944f, double eps_v = 0.03) const;
    /// The clutter share under the four-branch marginal (the existence channel `sup`'s x); NaN when not ok.
    float clutter_fraction_leaf_marginal(const std::vector<Eigen::Vector3f>& pts, float R, const door::LeafChannel& ch,
                                         float phi_max_rad = 2.0944f, double eps_v = 0.03) const;
    /// Mean per-point log-likelihood of the points under the believed state's mixture (= -association_nll; the aperture cause).
    float aperture_loglik(const std::vector<Eigen::Vector3f>& pts, float R) const { return -association_nll(pts, R); }

    // The wall fixes yaw, so there is no discrete-orientation ambiguity to report: the reported covariance
    // IS the 3×3 posterior Σ over [s,w,h]. Kept as a named accessor so publish/log call sites read cleanly.
    // ★Task E — HONEST UNCERTAINTY. The reported Σ is the posterior PLUS the model's own admitted error (model_error_var):
    // an estimate whose observations disagree with it must LOOK uncertain to whoever prices an action on it (the approach
    // offer's P(complete)). The error is EVIDENCE-DRIVEN (note_model_error): it is the move the last mask frame's residual
    // would make to [s, w] if trusted, so it falls to 0 as soon as the masks agree with the belief — nothing fixed.
    Eigen::Matrix<float, 3, 3> covariance_reported() const
    {
        Eigen::Matrix<float, 3, 3> S = Sigma_.topLeftCorner<3, 3>();
        S(0, 0) += model_var_s_;
        S(1, 1) += model_var_w_;
        return S;
    }
    // The part of that error a look from `viewpoint` (room frame) can still RESOLVE: what was measured from a viewpoint
    // like it (the view model's similarity, door_view_pool.h) and persisted there is unresolvable by looking again from
    // there, so the NBV must not count it as information to be had — the look's value falls after the look is done.
    Eigen::Matrix<float, 3, 3> covariance_resolvable(const Eigen::Vector2f& viewpoint) const
    {
        Eigen::Matrix<float, 3, 3> S = Sigma_.topLeftCorner<3, 3>();
        const float keep = 1.0f - unresolved_at(viewpoint);
        S(0, 0) += keep * model_var_s_;
        S(1, 1) += keep * model_var_w_;
        return S;
    }
    /// The model-error variances [s, w] (m^2) of the last mask frame; replaced every mask frame, 0 = the masks agree.
    [[nodiscard]] std::pair<float, float> model_error_var() const { return {model_var_s_, model_var_w_}; }
    /// Step 0 of the door-passable spec (2026-11-05): the last mask frame's WIDTH error inputs, for the log. r_w = hull width −
    /// mask width (px) as note_model_error used it; r_w_jambs = the same with the hull over the two jambs only (no leaf corners);
    /// J_w (px/m), R_w (px²); var_model_w = model_var_w_; var_post_w = the posterior Σ_ww the frame was judged against.
    struct WidthErrorDiag
    {
        float r_w = std::numeric_limits<float>::quiet_NaN(), r_w_jambs = std::numeric_limits<float>::quiet_NaN();
        float J_w = std::numeric_limits<float>::quiet_NaN(), R_w = std::numeric_limits<float>::quiet_NaN();
        float var_model_w = 0.f, var_post_w = 0.f;
        bool  valid = false;
    };
    [[nodiscard]] const WidthErrorDiag& last_width_error() const { return width_diag_; }
    /// The share of the last mask frame's points the door model explains (1 − mean clutter responsibility): the weight its
    /// mask-sides factor was given (explore_tour8). 1 when the frame had no points or no usable mask.
    [[nodiscard]] float last_mask_assoc() const { return last_mask_assoc_; }

    void  apply_constraints(DoorBeliefState& s) const;
    void  canonicalize(DoorBeliefState&) const {}   // wall fixes yaw ⇒ no symmetry fold

    int   gn_iters() const { return params_.gn_iters; }
    // Task 15: TWO panel primitives — the leaf hung from the believed jamb, and from the other (weight P(believed hinge),
    // set_hinge_prob) — so the mask's points are explained under the HINGE MARGINAL, never by sliding the aperture a width
    // to make the believed hinge fit (try75). P = 1 ⇒ the other leaf has no weight and no surface: the old model, exactly.
    int   n_prims()  const { return 2; }             // two hinge hypotheses (clutter is the +1)
    void  set_hinge_prob(float p) { p_hinge_ = std::isfinite(p) ? std::clamp(p, 0.f, 1.f) : 1.f; }
    // Task 15: the leaf ANGLE's posterior σ (rad). The mask places the aperture only THROUGH the leaf panel at the believed φ,
    // so an error δφ moves the s that explains it by ≈ (w/2)·|sin φ|·δφ: that is added to the frame's along-wall common mode
    // (common_mode_inv_diag), and a mask frame can no longer move s further than the leaf's own uncertainty lets it say
    // where the hole is. 0 (default) ⇒ the old frame weight.
    void  set_leaf_phi_sigma(float sd) { leaf_phi_sigma_ = std::isfinite(sd) ? std::max(0.f, sd) : 0.f; }
    float hinge_prob() const { return p_hinge_; }
    float sigma2()   const { return params_.sigma_base_m * params_.sigma_base_m; }
    Eigen::Matrix<float, 4, 4> transition() const { return Eigen::Matrix<float, 4, 4>::Identity(); }  // static
    Eigen::Matrix<float, 4, 1> process_noise_diag() const;
    Eigen::Matrix<float, 4, 1> prior_cov_diag() const;
    Eigen::Matrix<float, 4, 1> common_mode_inv_diag(const DoorFrame& frame) const;

    static bool self_test();

private:
    float update_core(const DoorFrame& frame)
    {
        note_model_error(frame);   // Task E: BEFORE the fit moves the mean — the disagreement is with what the belief believed
        return ai::update<N>(*this, state_, Sigma_, prior_mean_, frame);
    }
    float pending_steps() const { return std::isfinite(pending_k_) ? std::max(0.0f, pending_k_) : 1.0f; }
    // After a measured update that predicted from (x0, Sp): count its interval, and let the volatility learn from the update's
    // data factor — except on the FIRST update, whose correction of the seed is the prior being corrected, not motion (the
    // engine's had_posterior rule).
    void finish_update(const Eigen::Matrix<float, N, 1>& x0, const Eigen::Matrix<float, N, N>& Sp);
    // The same for a measurement with NO predict of its own (fuse_slide, fuse_along_wall): its interval is what the predicts since
    // the last measurement integrated (0 right after the cycle's mask update: no new move candidate, its data still count).
    // (L, eta): the measurement's data as a Gaussian factor on θ − x0 (volatility.h). A Kalman/PDA fuse hands it explicitly: its
    // Σ can GROW (the PDA spread term), so the factor is not recoverable from prior and posterior.
    void finish_measurement(const Eigen::Matrix<float, N, 1>& x0, const Eigen::Matrix<float, N, N>& P0,
                            const Eigen::Matrix4d& L, const Eigen::Vector4d& eta);
    rc::ai::volatility::State<N> vol_;
    rc::ai::volatility::Window<N> vol_window_;   // the recent updates a move may have started in (volatility.h)
    double steps_since_update_ = 0.0;   // predict periods since the last update the volatility learned from
    float  pending_k_ = std::numeric_limits<float>::quiet_NaN();   // periods the next predict integrates (NaN = unknown ⇒ 1)
    bool   had_posterior_ = false;
    // Unnormalized mixture terms [panel, clutter] at p (likelihood×prior). Shared by responsibilities()
    // (normalizes) and association_nll() (sums).
    std::array<float, 3> mixture_unnorm(const Eigen::Vector3f& p, const DoorBeliefState& s, float R) const;
    // Task E: the model error of the last mask frame, as variances on s and w (m^2), IN INFORMATION FORM. The frame's residuals
    // (hull width - mask width, px; predicted - measured midpoint, px) have predicted variance S = J^2 Sigma + R; trusting
    // them would move the coordinate by  d = Sigma J r / S  (the Kalman gain times the residual) and the error is d^2. A
    // frame with no lever on the coordinate (J -> 0: oblique, edge-on) gives d -> 0 — no information, no blow-up, no clamp;
    // a frame that agrees (r -> 0) gives 0, so the error decays with every agreeing view. It never moves the mean and is
    // REPLACED each mask frame (not accumulated).
    void note_model_error(const DoorFrame& frame);
    float model_var_s_ = 0.f, model_var_w_ = 0.f;
    WidthErrorDiag width_diag_;
    mutable float last_mask_assoc_ = 1.0f;   // set by accumulate_extra (const: a diagnostic of the evaluation)
    // Where (bearing/range seen from the aperture) the error was measured and how big it was there: the viewpoints a look
    // cannot improve on. One entry per distinct viewpoint (door_view_pool.h's similarity), updated in place.
    struct ErrView { float bearing = 0.f, range = 0.f, q = 0.f; };
    std::vector<ErrView> err_views_;
    [[nodiscard]] float unresolved_at(const Eigen::Vector2f& viewpoint) const;
    float p_hinge_ = 1.f;   // Task 15: P(the believed hinge); 1 = the single-hinge model
    float leaf_phi_sigma_ = 0.f;   // Task 15: the leaf angle's σ (rad), for the mask frame's along-wall common mode

    DoorBeliefState            state_;
    DoorBeliefParams           params_;
    Eigen::Matrix<float, 4, 4> Sigma_ = Eigen::Matrix<float, 4, 4>::Identity();
    Eigen::Matrix<float, 4, 1> prior_mean_ = Eigen::Matrix<float, 4, 1>::Zero();
    // The wall-support factor currently inside Σ / the mean, in information form (apply_wall_support replaces it).
    Eigen::Matrix4d sup_L_   = Eigen::Matrix4d::Zero();
    Eigen::Vector4d sup_eta_ = Eigen::Vector4d::Zero();
};

}  // namespace rc
