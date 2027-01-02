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
#include "../../common/ai_belief/volatility.h"   // rc::ai::volatility — inferred Q from class permanence prior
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
    // Leaf plane depth beyond the wall line (m, positive = out of the room, along -across_u).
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

    // Fixed template anchor N(tpl_w, prior_w_std^2) / N(tpl_h, prior_h_std^2) applied every frame
    // via accumulate_extra so persistent mask bias cannot random-walk w, h away from a standard leaf.
    float tpl_w = 0.70f;
    float tpl_h = 2.00f;

    // Length of the associated wall run (m, informational; s is not clamped to it — see apply_constraints).
    float wall_len = 0.0f;

    // Process noise Q per predict period is inferred around q0 = r * T0 * M from the door's
    // permanence prior (door.concept.toml [prior.permanence], common/ai_belief/volatility.h),
    // with M = [move_scale_m^2, prior_w_std^2, prior_h_std^2, recess_prior_std^2].
    float move_rate_per_day = 5.5e-5f;   // [prior.permanence] move_rate_per_day
    float move_scale_m      = 0.5f;      // [prior.permanence] move_scale_m
    float predict_period_s  = 0.1f;      // T0: elapsed-time unit (s)
    float volatility_sigma  = 2.0f;      // σ_ω
    float volatility_memory = 0.995f;    // λ per period (⚠ unmeasured)

    // Per-frame COMMON-MODE error (shared by all points of a mask → doesn't average out; Woodbury cap in the
    // engine, so N correlated points can't collapse σ). chain_cov_s (pose-chain along-wall var) adds to s.
    float common_mode_s_std  = 0.03f;
    // Wide per-frame shared error on w,h (cap 1/std^2 below anchor precision 1/prior_{w,h}_std^2)
    // so a single over-/under-segmented mask only nudges w,h.
    float common_mode_wh_std = 0.35f;

    // Leaf plane depth d (fourth DOF of θ=[s,w,h,d], rendered via Aperture::depth): unbounded Gaussian
    // prior N(0, T^2/12 + σ_b^2) centred on the wall line, authored by DoorFit::make_belief_params.
    // Must stay unbounded so registration offsets do not pin d and leak into s or w.
    float recess_prior_m   = 0.0f;   // prior mean of d (m)
    float recess_prior_std = 0.0f;   // prior σ of d (m); 0 ⇒ d is pinned at its prior

    // Optimiser
    int   gn_iters = 4;
    float fd_eps   = 1e-3f;
};

// Depth-free image-column observation of the mask's outermost left/right edges (CameraAPI pinhole
// u = fx*X/Y + cx). Jamb corners sit on the wall's room-side face (shifted by jamb_depth); censored
// (NaN) when touching the image border. var is per-side independent (px^2); var_common is shared.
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
    float chain_cov_n = 0.0f;   // across-wall position variance from the pose chain (m²; common mode of d)
    // View-novelty weight multiplying frame information (R and common mode divided by weight) so
    // repeated frames from a parked viewpoint do not count as independent observations.
    float weight = 1.0f;
    std::optional<MaskBearings> bearings;   // mask left/right columns (empty = not measured)
};

class DoorBelief
{
public:
    static constexpr int N = 4;   // [s, w, h, d] — d is leaf plane depth
    // ⚠ Reported state is [s, w, h] (kReported = 3); d is internal (recess(), recess_sd()).
    // Consumers of covariance(), NBV info, DOF tables, and RT cov must size by kReported, never N.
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
    // Seed along-wall placement prior σ (clears correlations and resets sup_L_/sup_eta_).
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
    // Reframe aperture onto line (O_line, u_line) weighted by wall membership frac in [0, 1]
    // (u_line within ±pi/2 of wall_u). Keeps s unchanged so along-wall support/Σ stay valid;
    // shifts only the data-driven share of d: d -= frac * off * max(0, 1 - Σ_dd/σ_r^2).
    // Returns {applied across offset (m), applied rotation (rad)}.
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
    // Leaf plane depth beyond the wall line (m) and its posterior σ.
    float recess()    const { return state_.d; }
    float recess_sd() const { return std::sqrt(std::max(0.0f, Sigma_(3, 3))); }
    door::Aperture aperture()   const { return aperture_at(state_); }
    door::LeafPose leaf_pose_at(const DoorBeliefState& s) const { return door::leaf_pose(aperture_at(s), params_.leaf); }
    door::LeafPose leaf_pose()  const { return leaf_pose_at(state_); }
    // Estimated per cycle (DoorFitter::estimate_phi) from silhouette agreement with actuation prior;
    // stays outside theta ([s, w, h, d]).
    void  set_leaf_phi(float phi) { params_.leaf.phi = phi; }
    void  set_leaf_hinge(door::HingeSide h) { params_.leaf.hinge = h; }
    void  set_leaf_swing(float swing) { params_.leaf.swing = swing; }   // MAP swing side (±1)
    // Fuse Gaussian observation of aperture slide along wall, innovation ds (m) with variance var:
    // 1-D Kalman update on [s, w, h] through Σ's first column. No-op if var <= 0 or non-finite.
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
    // PDA update of augmented [s, w, h, b] observing z = s + b (H = [1 0 0 1]) with innovation nu,
    // variance R, and association weight beta in [0, 1] (door_opening_edges.h). Updates Σ, state,
    // and caller's bias / Pb / c.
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
        // Volatility factor on θ obtained by conditioning offset b on θ:
        //   h = e_s + Σ⁻¹c,  V = R + Pb − cᵀΣ⁻¹c,  (L, eta) = (β·hhᵀ/V, β·h·ν/V).
        // ⚑ Second-order caveats: (i) h = e_s + Σ⁻¹c is derived under the "stayed" prior rather than
        //   post-move branches; (ii) the PDA β(1-β)ν² spread term is outside this power-likelihood factor.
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

    // Static wall-support prior factor P(s, w | wall) ∝ Φ((s-a)/σ)*Φ((b-s-w)/σ) (door_wall_support.h):
    // REPLACED each call in information form (never accumulated across cycles). When Pb > 0, runs on
    // augmented [s, w, h, d, b] so b and c move with s. Tempered by wall membership `member` in [0, 1],
    // carrying (1 - member) of the previous factor so falling membership does not drop along-wall info.
    // Returns tempered log support at the new mean.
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

    // Mask update sharing the scan registration offset b with LiDAR (door_opening_edges.h): runs
    // update_core(), extracts information (J = Σ1^-1 - Σ0^-1, g), and folds it as an observation of
    // [s + b, w, h] on augmented [s, w, h, b]. Caller removes pose chain from frame common mode since b carries it.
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

    // ── Hinge branch: leaf-angle free energy with aperture [s, w, h] held fixed ──────────────────
    // Holding s breaks the s-vs-phi degeneracy. Returns 0.5 * sum d^2 / (sigma^2 + R_i) in nats
    // (comparable across angles for the same room-frame cloud). Empty/non-leaf clouds yield a flat curve.
    [[nodiscard]] float phi_free_energy(const DoorFrame& f, float phi) const;

    // Ray-based leaf free energy using sensor origin so through-rays past an open doorway are scored.
    [[nodiscard]] float phi_ray_free_energy(const rc::ai::LidarRays& rays, float phi) const;

    // Diagnostic ray explanation at a given phi: mean_signed_m < 0 means returns stop short of the
    // modelled leaf (occluder/floor/frame); > 0 means rays fly past the leaf.
    struct RayExplain { int n_hit = 0; int n_explained = 0; float mean_signed_m = 0.0f; };
    [[nodiscard]] RayExplain phi_ray_explain(const rc::ai::LidarRays& rays, float phi, float tol_m) const;
    [[nodiscard]] std::vector<std::pair<float, float>>
    phi_ray_likelihood(const rc::ai::LidarRays& rays, float phi_min, float phi_max, int nstep) const;

    // ── Full-field ray response (wall with opening + leaf, marginalising placement nuisances) ────
    // Models every ray in the doorway (stopping or flying through) against wall + opening + leaf:
    //   · surface hit at t  : (1 - w_u - eps) N(rho; t, sigma) + w_u U[0,t) + eps U(t,cap]
    //   · through opening   : (1 - w_u) U(t_ap, cap] + w_u U[0, t_ap)
    // Log densities are summed across rays (never averaged) with depth and lateral placement
    // nuisances marginalised out on the grid below.
    struct FieldNuisance
    {
        float depth_lo = -0.20f, depth_hi = 0.20f;   // wall/leaf offset across the wall (m)
        int   depth_n  = 9;
        float lat_lo   = -0.06f, lat_hi   = 0.06f;   // aperture placement along the wall (m)
        int   lat_n    = 3;
        float w_unexp  = 0.10f;   // P(return short of the model: a person, clutter, the frame)
        float eps_beyond = 0.03f; // P(return beyond it: a miss, a reflective surface)
        int   max_rays = 400;     // stride-subsampled; cost is nstep * depth_n * lat_n * rays
        float ray_icc  = -1.0f;   // phi_field_loglik only: < 0 ⇒ derived from the nuisance grid
        // Slide prior N(0, lat_sigma^2) for phi_field_loglik (<= 0 ⇒ uniform over grid).
        float lat_sigma = -1.0f;
        // Also score leaf hung from the other jamb (FieldResult::loglik_other), sharing nuisances/tempering.
        bool other_hinge = false;
        // Also score leaf swung to the other side of the wall (FieldResult::loglik_swing, loglik_both).
        bool other_swing = false;
        // Background room wall segments (room frame, excluding door's own wall) modelled under every
        // leaf hypothesis so returns on adjacent walls are not misattributed to a swung leaf.
        std::vector<std::array<Eigen::Vector2f, 2>> room_walls;
        // Per-frame normal-offset uncertainty σ (m) for room_walls, marginalised on the depth grid
        // so room walls carry the same placement nuisance as the door's wall (<= 0 ⇒ rigid).
        float room_wall_sigma = 0.0f;
        // Along-wall extent [wall_seg_lo, wall_seg_hi] (m from wall_O along wall_u) of the door's
        // wall segment; adds log Φ((s+lat-lo)/σ) + log Φ((hi-s-lat-w)/σ) to the slide prior. NaN = unbounded.
        float wall_seg_lo = std::numeric_limits<float>::quiet_NaN(), wall_seg_hi = std::numeric_limits<float>::quiet_NaN();
        // When > 0, depth grid cells represent leaf offset ν from d̂ with wall moving by E[wall|ν] = k·ν,
        // k = σ_w^2 / (σ_w^2 + σ_d^2), rather than locking wall and leaf together. 0 ⇒ uniform common offset.
        float leaf_depth_sd = 0.0f;
        float wall_depth_sd = 0.0f;   // σ_w (m): door wall offset uncertainty in sweep frame (with leaf_depth_sd > 0)
        // Reference/test path: disables reach prefilter and per-cell wall-marginal cache (also used
        // to populate FieldResult::n_reach_violations).
        bool exhaustive_leaf = false;
    };
    [[nodiscard]] std::vector<std::pair<float, float>>
    phi_field_likelihood(const rc::ai::LidarRays& rays, float phi_min, float phi_max, int nstep,
                         const FieldNuisance& nz) const;

    // ── Tempered full-field log-likelihood ───────────────────────────────────────────────────────
    // Raises joint log-likelihood to beta = n_eff / n_inf before marginalising nuisances, where
    // n_inf = sum_i (1 - exp(-D_i)) counts phi-discriminating rays and n_eff = n_inf / (1 + (n_inf - 1)*rho)
    // accounts for shared grid-discretisation common mode rho = s_c^2 / (s_c^2 + sigma^2) (or ray_icc >= 0).
    struct FieldResult
    {
        std::vector<std::pair<float, float>> loglik;   // (phi, tempered log-likelihood), max == 0
        float n_inf    = 0.0f;   // rays that discriminate between angles (soft count)
        float beta     = 1.0f;   // power applied to the joint log-likelihood
        float rho      = 0.0f;   // the intraclass correlation used
        float lat_map  = 0.0f;   // MAP aperture slide along the wall (m) — a placement error, if large
        float depth_map = 0.0f;  // MAP wall/leaf offset across the wall (m)
        int   n_rays   = 0;      // rays scored (after stride subsampling)
        int   n_cells  = 0;      // diagnostic: nuisance cells scored (depth × slide); 0 if no rays scored
        int   depth_n  = 0;      // diagnostic: depth cells (dn) of that grid
        // Populated only when exhaustive_leaf is true; prefilter is exact iff n_reach_violations == 0.
        long  n_reach_hits = 0, n_reach_violations = 0;
        // FieldNuisance::other_hinge only: other jamb curve on the same scale (joint max == 0).
        std::vector<std::pair<float, float>> loglik_other;
        // FieldNuisance::other_swing only: flipped swing (and both flipped) on the same scale.
        std::vector<std::pair<float, float>> loglik_swing, loglik_both;
        // Tempered log-likelihood per slide cell (offset from s, m) marginalised over leaf angles,
        // hinges, and depth, without the slide prior.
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
    // Age the belief with no measurement: Σ += k*Q, k = dt / T0, mean held (T0 = dt_nominal_s if > 0, else predict_period_s).
    void  inflate_for_age(float dt_s, float dt_nominal_s)
    {
        const float T0 = dt_nominal_s > 1e-6f ? dt_nominal_s : params_.predict_period_s;
        pending_k_ = (dt_s >= 0.0f and T0 > 0.0f) ? dt_s / T0 : std::numeric_limits<float>::quiet_NaN();
        predict();
    }
    // ── Inferred volatility ──
    rc::ai::volatility::Hyperprior<N> hyperprior() const;
    Eigen::Matrix<float, N, 1> process_noise_step() const    // Q per predict period: e^ω (q0 before first update)
    { return vol_.q(hyperprior()).template cast<float>(); }
    Eigen::Matrix<float, N, 1> process_noise_prior() const   // class q0 = r * T0 * M
    { return hyperprior().q0().template cast<float>(); }
    Eigen::Matrix<double, N, 1> log_volatility() const { return vol_.log_q(hyperprior()); }
    double last_jump_p() const { return vol_.last_p; }        // P(moved | data) of last update
    double last_jump_log_bf() const { return vol_.last_log_bf; }
    // Fisher information on [s, w, h] with d marginalised via Schur complement (regularised by 1/Σ_dd)
    // so views confounded with d are not credited as pure [s, w, h] information.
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
    // Variance (px^2) added to the mask-sides midpoint for partial-mask coverage: (hull_w - mask_w)^2/12
    // at the current mean (0 if censored or hull off-camera). Called once per frame before Gauss-Newton.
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
    // Clutter fraction with leaf angle marginalised over phi_curve (unnormalised posterior weights);
    // empty or weightless curve reduces to clutter_fraction().
    float clutter_fraction_leaf_marginal(const std::vector<Eigen::Vector3f>& pts, float R,
                                         std::span<const std::pair<float, float>> phi_curve) const;

    // Four-branch leaf marginal (hinge × swing, each with its own phi filter weighted by LeafChannel
    // hinge/swing LLR). ok is false when the channel has not stepped yet (caller falls back to single-swing).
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

    // Reported 3×3 covariance over [s, w, h]: posterior Σ plus evidence-driven model error variance
    // (model_var_s_, model_var_w_ from note_model_error, which decays to 0 when masks agree).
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
    /// Last mask frame's width-error diagnostic inputs: r_w = hull_w - mask_w (px), r_w_jambs
    /// (jambs-only hull), J_w (px/m), R_w (px^2), var_model_w, and var_post_w.
    struct WidthErrorDiag
    {
        float r_w = std::numeric_limits<float>::quiet_NaN(), r_w_jambs = std::numeric_limits<float>::quiet_NaN();
        float J_w = std::numeric_limits<float>::quiet_NaN(), R_w = std::numeric_limits<float>::quiet_NaN();
        float var_model_w = 0.f, var_post_w = 0.f;
        bool  valid = false;
    };
    [[nodiscard]] const WidthErrorDiag& last_width_error() const { return width_diag_; }
    /// Share of the last mask frame's points explained by the door model (1 - mean clutter
    /// responsibility), used to weight its mask-sides factor (1 when no points/mask).
    [[nodiscard]] float last_mask_assoc() const { return last_mask_assoc_; }

    void  apply_constraints(DoorBeliefState& s) const;
    void  canonicalize(DoorBeliefState&) const {}   // wall fixes yaw ⇒ no symmetry fold

    int   gn_iters() const { return params_.gn_iters; }
    // Two panel primitives (leaf on believed jamb vs other jamb, weighted by p_hinge_) so masks
    // are explained under the hinge marginal rather than by sliding the aperture. P = 1 disables other leaf.
    int   n_prims()  const { return 2; }             // two hinge hypotheses (clutter is the +1)
    void  set_hinge_prob(float p) { p_hinge_ = std::isfinite(p) ? std::clamp(p, 0.f, 1.f) : 1.f; }
    // Leaf-angle posterior σ (rad): adds ((w/2)*|sin φ|*σ)^2 to the frame's along-wall common mode
    // so mask uncertainty through φ limits how far a mask can move s. 0 disables.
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
        note_model_error(frame);   // must run BEFORE ai::update moves the mean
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
    // Compute model error variances on s and w (m^2) from mask-sides residuals via d = Sigma*J*r / (J^2*Sigma + R),
    // variance = d^2; replaced each mask frame without moving the mean.
    void note_model_error(const DoorFrame& frame);
    float model_var_s_ = 0.f, model_var_w_ = 0.f;
    WidthErrorDiag width_diag_;
    mutable float last_mask_assoc_ = 1.0f;   // set by accumulate_extra (const: a diagnostic of the evaluation)
    // Where (bearing/range seen from the aperture) the error was measured and how big it was there: the viewpoints a look
    // cannot improve on. One entry per distinct viewpoint (door_view_pool.h's similarity), updated in place.
    struct ErrView { float bearing = 0.f, range = 0.f, q = 0.f; };
    std::vector<ErrView> err_views_;
    [[nodiscard]] float unresolved_at(const Eigen::Vector2f& viewpoint) const;
    float p_hinge_ = 1.f;          // P(believed hinge); 1 = single-hinge model
    float leaf_phi_sigma_ = 0.f;   // leaf angle σ (rad), for mask along-wall common mode

    DoorBeliefState            state_;
    DoorBeliefParams           params_;
    Eigen::Matrix<float, 4, 4> Sigma_ = Eigen::Matrix<float, 4, 4>::Identity();
    Eigen::Matrix<float, 4, 1> prior_mean_ = Eigen::Matrix<float, 4, 1>::Zero();
    // The wall-support factor currently inside Σ / the mean, in information form (apply_wall_support replaces it).
    Eigen::Matrix4d sup_L_   = Eigen::Matrix4d::Zero();
    Eigen::Vector4d sup_eta_ = Eigen::Vector4d::Zero();
};

}  // namespace rc
