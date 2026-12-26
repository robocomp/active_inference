// cylinder_belief.cpp — see cylinder_belief.h.
#include "cylinder_belief.h"

namespace rc
{
namespace prim = rc::ai::prim;
using Vec4 = CylinderEngineModel::Vec4;
using Mat4 = CylinderEngineModel::Mat4;

// ── geometry glue ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
prim::Cyl CylinderBelief::cyl_of(const CylinderState& s) const
{
    const auto span = params_.span();
    return {double(s.cx), double(s.cy), double(span.z0(s.H)), double(span.z1(s.H)), double(s.r)};
}

// p = (cx, cy, z0, z1, r) ← θ = (cx, cy, H, r): the support base z0 is held (floor, or the staged support top), a hanging body's
// underside follows H.
Eigen::Matrix<double, 5, 4> CylinderBelief::J_of() const
{
    Eigen::Matrix<double, 5, 4> J = Eigen::Matrix<double, 5, 4>::Zero();
    J(0, 0) = 1.0; J(1, 1) = 1.0;
    J(2, 2) = params_.span().hangs() ? 1.0 : 0.0;
    J(3, 2) = 1.0;
    J(4, 3) = 1.0;
    return J;
}

bool CylinderBelief::ray_form(const Eigen::Vector3f& p, const CylinderState& s, double& t, double& m, Eigen::Matrix<double, 4, 1>* dt,
                              Eigen::Matrix<double, 4, 1>* dm) const
{
    if (not view_origin_) return false;
    const prim::Cyl c = cyl_of(s);
    const Eigen::Vector3d o = view_origin_->cast<double>(), d = p.cast<double>() - o;
    const double rho = d.norm();
    if (not (rho > 0.0)) return false;
    // A camera origin inside the solid cannot happen for a real camera; if it does, the ray form is not used (the SDF form is).
    if (prim::sdf(c, o) <= 0.0) return false;
    prim::RayHit h;
    prim::Grad<prim::Cyl> gt, gm;
    prim::ray_entry(c, o, d / rho, rho, h, dt ? &gt : nullptr, dm ? &gm : nullptr);
    t = h.t; m = h.m;
    const Eigen::Matrix<double, 5, 4> J = J_of();
    if (dt) *dt = J.transpose() * gt;
    if (dm) *dm = J.transpose() * gm;
    return true;
}

// ── camera points ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
float CylinderEngineModel::sdf_prim(const Eigen::Vector3f& p, const State& s, int) const
{
    double t = 0.0, m = 0.0;
    if (b->ray_form(p, s, t, m, nullptr, nullptr)) return float(t - double((p - *b->view_origin_).norm()));
    return float(prim::sdf(b->cyl_of(s), p.cast<double>()));
}
CylinderEngineModel::Vec4 CylinderEngineModel::sdf_jacobian(const Eigen::Vector3f& p, const State& s, int) const
{
    double t = 0.0, m = 0.0;
    Eigen::Matrix<double, 4, 1> dt;
    if (b->ray_form(p, s, t, m, &dt, nullptr)) return dt.cast<float>();
    prim::Grad<prim::Cyl> g;
    (void)prim::sdf(b->cyl_of(s), p.cast<double>(), &g);
    return (b->J_of().transpose() * g).cast<float>();
}
std::array<float, 3> CylinderEngineModel::responsibilities(const Eigen::Vector3f& p, const State& s, float R) const
{
    double t = 0.0, m = 0.0;
    if (b->ray_form(p, s, t, m, nullptr, nullptr))
    {
        const double r = t - double((p - *b->view_origin_).norm());
        const double lb = rc::ai::parts::log_Phi(m / b->sigma_lat(p)) - 0.5 * r * r / double(std::max(1e-9f, R));
        return b->point_mix_.responsibilities(b->params_, p, R, LogTerm{lb});
    }
    return b->point_mix_.responsibilities(b->params_, p, R, SdfTerm{float(prim::sdf(b->cyl_of(s), p.cast<double>()))});
}
double CylinderEngineModel::point_energy(const Eigen::Vector3f& p, const State& s, float R) const
{
    double t = 0.0, m = 0.0;
    if (b->ray_form(p, s, t, m, nullptr, nullptr))
    {
        const double r = t - double((p - *b->view_origin_).norm());
        const double lb = rc::ai::parts::log_Phi(m / b->sigma_lat(p)) - 0.5 * r * r / double(std::max(1e-9f, R));
        return b->point_mix_.point_energy(b->params_, p, R, LogTerm{lb});
    }
    return b->point_mix_.point_energy(b->params_, p, R, SdfTerm{float(prim::sdf(b->cyl_of(s), p.cast<double>()))});
}
float CylinderEngineModel::sigma2() const
{
    const auto& P = b->params_;
    return P.sigma_base_m * P.sigma_base_m + P.model_sigma_m * P.model_sigma_m;
}

// EC1 as the box (CountableBelief::camera_aux): e and √κ from z = m/σ_lat; ∂m/∂θ is analytic here (ray_entry's dm_dp).
template <class P>
bool CylinderEngineModel::point_aux(const Eigen::Vector3f& p, const State& s, int, float& e, Vec4& J, P& Jq) const
{
    double t = 0.0, m = 0.0;
    Eigen::Matrix<double, 4, 1> dm;
    if (not b->ray_form(p, s, t, m, nullptr, &dm)) return false;
    const double sig = b->sigma_lat(p);
    double sk = 0.0;
    e = float(rc::ai::parts::log_Phi_pseudo_residual(m / sig, sk));
    for (int j = 0; j < 4; ++j) J(j) = std::isfinite(dm(j)) ? float(sk * dm(j) / sig) : 0.0f;
    if constexpr (P::RowsAtCompileTime > 0) Jq.setZero();
    return true;
}
template bool CylinderEngineModel::point_aux<Eigen::Matrix<float, 0, 1>>(const Eigen::Vector3f&, const State&, int, float&, Vec4&,
                                                                          Eigen::Matrix<float, 0, 1>&) const;

// ── camera extras: the top anchor on H, as CountableBelief::accumulate_top (the 1-D form on index 2) ───────────────────────────────
void CylinderEngineModel::accumulate_camera_extra(const State& s, const Frame& f, Mat4& Id, Vec4& bd, double* E) const
{
    const auto& P = b->params_;
    if (not (f.z_top_obs > 0.0f and P.top_no_float_precision > 0.0f)) return;
    const float c = std::clamp(f.top_censor, 0.0f, 1.0f);
    const float target = f.z_top_obs + P.top_no_float_margin_m;
    const float lam = P.top_no_float_precision * (1.0f - c + (target > s.H ? c : 0.0f));
    Id(2, 2) += lam;
    bd(2) += lam * (target - s.H);
    if (E) *E += 0.5 * double(lam) * double(target - s.H) * double(target - s.H);
}

// ── containment: the disc stays inside the room ─────────────────────────────────────────────────────────────────────────────────
// Per the nearest wall feature: the wall's position along the outward direction u minus the support function h(u) = c·u + r of the
// disc (prim::support). gap < 0 ⇒ the disc crosses; E = ½ λ gap², λ = 1/(σ_model² + σ_wall²) as the box's. No wall latent here (the
// wall error is the staged σ, the box's stand-in for a non-staged edge): wo is not read.
void CylinderEngineModel::accumulate_containment(const State& s, const Frame& f, const rc::ai::engine::WallOffset&, Mat4& Id, Vec4& bd,
                                                 double* E) const
{
    const CountableBeliefParams& P = b->params_;
    if (not (P.model_sigma_m > 0.0f)) return;
    const bool poly = f.room_polygon.size() >= 3;
    if (not poly and not f.wall.ok) return;
    namespace ct = rc::containment;
    const Eigen::Vector2f c(s.cx, s.cy);
    Eigen::Vector2d u_out;       // the outward direction at the nearest wall feature
    double wall_pos = 0.0;       // the wall's position along u_out
    if (poly)
    {
        const ct::Signed sd = ct::signed_distance(c, f.room_polygon, f.wall.ok, f.wall.p, f.wall.n);
        const std::size_t i0 = std::size_t(sd.edge), n = f.room_polygon.size();
        const Eigen::Vector2f a = f.room_polygon[i0], ab = f.room_polygon[(i0 + 1) % n] - a;
        const Eigen::Vector2f foot = a + sd.t * ab;
        const float dist = std::abs(sd.d);
        if (dist > 0.0f) u_out = ((sd.d >= 0.0f ? foot - c : c - foot) / dist).cast<double>();
        else u_out = (-ct::inward_normal(f.room_polygon, sd.edge)).cast<double>();   // on the boundary: the edge's outward normal
        wall_pos = double(foot.x()) * u_out.x() + double(foot.y()) * u_out.y();
    }
    else
    {
        u_out = (-f.wall.n).cast<double>();
        wall_pos = double(f.wall.p.x()) * u_out.x() + double(f.wall.p.y()) * u_out.y();
    }
    const prim::Cyl cyl = b->cyl_of(s);
    prim::Grad<prim::Cyl> dh;
    const double gap = wall_pos - prim::support(cyl, u_out, &dh);
    if (not (gap < 0.0)) return;                                       // inside: exactly 0
    const float vs = f.wall.ok ? f.wall.sigma_m * f.wall.sigma_m : 0.0f;   // ⚠ the box's stand-in σ² of a wall edge
    const float lam = 1.0f / (P.model_sigma_m * P.model_sigma_m + vs);
    const Vec4 J = -(b->J_of().transpose() * dh).cast<float>();       // ∂gap/∂θ
    Id.noalias() += lam * (J * J.transpose());
    bd.noalias() += -lam * float(gap) * J;
    if (E) *E += 0.5 * double(lam) * gap * gap;
}

// ── LiDAR: the model's own channel ───────────────────────────────────────────────────────────────────────────────────────────────
const rc::ai::beam::BeamConfig& CylinderEngineModel::beam_config() const { return b->params_.beam; }

void CylinderEngineModel::beam_accumulate(const State& s_L, const Frame& f, Mat4* I, Vec4* b_, double* E) const
{
    if (not I and not E) return;
    if (rc::ai::beam::beam_readiness(f.beam, b->params_.beam) != rc::ai::beam::Readiness::kMeasured) return;   // no rays: nothing touched
    Eigen::Matrix<double, 4, 4> W = Eigen::Matrix<double, 4, 4>::Zero();
    Eigen::Matrix<double, 4, 1> g = Eigen::Matrix<double, 4, 1>::Zero();
    double Ev = 0.0;
    rc::ai::beam::accumulate_beam_rays_convex<prim::Cyl, 4>(b->cyl_of(s_L), b->J_of(), f.beam, b->params_.beam, I ? &W : nullptr,
                                                             I ? &g : nullptr, E ? &Ev : nullptr);
    if (I) { *I += W.cast<float>(); *b_ += (-g).cast<float>(); }   // the hook adds the NEGATIVE gradient (g = +∇E)
    if (E) *E += Ev;
}

// ── constraints, priors, process ─────────────────────────────────────────────────────────────────────────────────────────────────────
bool CylinderEngineModel::in_support(const State& s) const
{
    return std::isfinite(s.cx) and std::isfinite(s.cy) and std::isfinite(s.H) and std::isfinite(s.r)
           and s.H - b->params_.span().z0(s.H) > 0.0f and s.r > 0.0f;
}
// Δ per DOF: the box's layer spread on (cx, cy, H); r is half of w (w = 2r), so its spread is half the box's w entry.
CylinderEngineModel::Vec4 CylinderEngineModel::shape_spread() const
{
    const auto& L = b->params_.layer_spread_m;
    return (Vec4() << L[0], L[1], L[2], 0.5f * L[3]).finished();
}
// r's prior variance: the card's radius std when set, else the box's w entry / 4 (w = 2r). ⚠ the second is a stand-in until a card states it.
static float radius_var(const CountableBeliefParams& P)
{
    return P.prior_radius_std > 0.0f ? P.prior_radius_std * P.prior_radius_std : P.prior_footprint_std * P.prior_footprint_std / 4.0f;
}
CylinderEngineModel::Vec4 CylinderEngineModel::prior_cov_diag() const
{
    const auto& P = b->params_;
    return (Vec4() << P.prior_pos_std * P.prior_pos_std, P.prior_pos_std * P.prior_pos_std, P.height_prior_var(), radius_var(P)).finished();
}
// The class permanence prior (as CountableEngineModel::jump_var): a move is a step of move_scale_m on (cx, cy); a different instance
// of the class may be put in the slot, so (H, r) jump by their class prior variances.
CylinderEngineModel::Vec4 CylinderEngineModel::jump_var() const
{
    const auto& P = b->params_;
    const float m2 = P.move_scale_m * P.move_scale_m, H2 = P.prior_height_std * P.prior_height_std;
    return (Vec4() << m2, m2, H2, radius_var(P)).finished();
}
double CylinderEngineModel::jump_prob() const
{
    const auto& P = b->params_;
    return -std::expm1(-double(P.move_rate_per_day) * double(P.predict_period_s) / 86400.0);
}
CylinderEngineModel::Vec4 CylinderEngineModel::process_noise_diag() const
{
    const auto& P = b->params_;
    return float(double(P.move_rate_per_day) * double(P.predict_period_s) / 86400.0) * jump_var();   // no new constant noise
}
rc::ai::engine::VolatilityConfig CylinderEngineModel::volatility() const
{
    const auto& P = b->params_;
    rc::ai::engine::VolatilityConfig v;
    v.infer = P.volatility_infer;
    v.sigma_omega = P.volatility_sigma;
    const Vec4 M = jump_var();
    v.jump_var.assign(M.data(), M.data() + 4);
    v.jump_prob = jump_prob();
    v.capped_discount = P.capped_move_discount;
    v.outlier_rate = P.frame_outlier_rate;
    v.outlier_spread_m = P.frame_outlier_spread_m;
    if (P.replace_share < 1.0f)
    {
        Vec4 Ms = M;
        Ms(2) = 0.0f; Ms(3) = 0.0f;   // H, r: the same object moved keeps its size
        v.jump_var_same.assign(Ms.data(), Ms.data() + 4);
        v.replace_share = std::max(0.0, double(P.replace_share));
    }
    return v;
}
rc::ai::engine::SolverConfig CylinderEngineModel::solver() const
{
    const auto& P = b->params_;
    rc::ai::engine::SolverConfig c;
    c.iters_max = P.gn_iters_max;
    c.tol_m = P.gn_tol_m;
    c.tol_rad = P.gn_tol_rad;
    c.tol_sigma = P.gn_tol_sigma;
    c.reject_all_for_test = P.gn_reject_all_for_test;
    c.gn_trace = P.gn_trace;
    c.diag_cam = P.diag_cam;
    return c;
}
// Position has no class mean (centred on the seed); H and r have: the instance's H prior (resting: above the staged base), the radius.
Eigen::Matrix<double, 4, 1> CylinderEngineModel::class_prior_mean(const State& seed, const Frame&) const
{
    const auto& P = b->params_;
    Eigen::Matrix<double, 4, 1> x = seed.vec().cast<double>();
    x(2) = double(P.height_prior_mean());
    x(3) = P.prior_radius_m > 0.0f ? double(P.prior_radius_m) : 0.5 * double(P.prior_footprint_m);
    return x;
}
const CylinderEngineModel::State& CylinderEngineModel::state() const { return b->state_; }
void CylinderEngineModel::set_state(const State& s) { b->state_ = s; }
CylinderEngineModel::Mat4 CylinderEngineModel::covariance() const { return b->Sigma_; }
void CylinderEngineModel::set_covariance(const Mat4& S) { b->Sigma_ = S; }

static_assert(rc::ai::engine::PersistentModel<CylinderEngineModel>, "CylinderEngineModel must satisfy the engine's concept");
static_assert(rc::ai::engine::HasBeamHook<CylinderEngineModel>, "the cylinder's LiDAR channel is the model's own");
static_assert(rc::ai::engine::PersistentEngine<CylinderEngineModel>::kContainment, "containment hook signature drifted");

// ── the belief ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
// A resting body's underside sits on a support top known to σ_b² (+ contact roughness): a point's R grows by (∂sdf/∂base)²·σ² — the
// box's add_bottom_face_variance, with ∂sdf/∂base by a central difference on the span's base.
void CylinderBelief::add_bottom_face_variance(CountableFrame& f) const
{
    const float v = params_.bottom_face_var();
    if (not (v > 0.0f) or f.points.empty()) return;
    const float sig2 = CylinderEngineModel{const_cast<CylinderBelief*>(this)}.sigma2();
    const double e = double(params_.fd_eps);
    prim::Cyl up = cyl_of(state_), dn = up;
    up.z0 += e; dn.z0 -= e;
    const std::size_t n_given = f.R.size();
    f.R.resize(f.points.size());
    for (std::size_t i = 0; i < f.points.size(); ++i)
    {
        const float R = (i < n_given and f.R[i] > 0.0f) ? f.R[i] : sig2;
        const Eigen::Vector3d p = f.points[i].cast<double>();
        const double g = (prim::sdf(up, p) - prim::sdf(dn, p)) / (2.0 * e);
        f.R[i] = R + float(g * g) * v;
    }
}

static bool lidar_measured(const CountableFrame& f, const CountableBeliefParams& P)
{
    return rc::ai::beam::beam_readiness(f.beam, P.beam) == rc::ai::beam::Readiness::kMeasured;
}

// The frame's 6-arrays (cx, cy, H, w, h, yaw) onto (cx, cy, H, r): r ← the w entry, its VARIANCES ÷ 4 (w = 2r); the correlations
// (rho_*) carry over as they are. The size common mode (chain_cov_size) reaches (H, r) through those arrays — the fitter folds it into
// sig2_* / fresh_* — so it is not added a second time here; the yaw entry is ignored.
rc::ai::engine::FrameLatents<4> CylinderBelief::frame_latents(const CountableFrame& f) const
{
    rc::ai::engine::FrameLatents<4> fl;
    const auto rho = [](const std::array<float, 6>& a) { return std::array<float, 4>{a[0], a[1], a[2], a[3]}; };
    const auto var = [](const std::array<float, 6>& a) { return std::array<float, 4>{a[0], a[1], a[2], 0.25f * a[3]}; };
    fl.rho_cam = rho(f.rho_cam);   fl.rho_L = rho(f.rho_L);
    fl.sig2_cam = var(f.sig2_cam); fl.sig2_L = var(f.sig2_L);
    fl.fresh_c = var(f.fresh_cam); fl.fresh_L = var(f.fresh_L); fl.fresh_c_01 = f.fresh_cam_xy; fl.run_cam = var(f.run_cam);
    fl.rho_chain  = f.rho_chain;
    fl.sigma_pose = f.sigma_pose;
    fl.chain_dr   = f.chain_dr;
    fl.robot_xy   = f.robot_xy;
    fl.camera_xy  = f.camera_xy;
    fl.view       = f.view;
    fl.camera_measured = not f.points.empty();
    fl.lidar_measured  = lidar_measured(f, params_);
    fl.foreign_boxes   = f.foreign_boxes;
    fl.mask_error_rate = f.mask_error_rate;
    fl.camera_origin   = f.view_cam;
    fl.q_scale         = (f.dt_s >= 0.0f and params_.predict_period_s > 0.0f) ? f.dt_s / params_.predict_period_s : 1.0f;
    fl.camera_weight   = f.look_weight;
    fl.lidar_weight    = f.lidar_look_weight;
    fl.noise_scale     = f.noise_scale;
    return fl;
}

float CylinderBelief::update(const CountableFrame& frame_in)
{
    CountableFrame resting;
    const CountableFrame* fp = &frame_in;
    if (params_.bottom_face_var() > 0.0f)
    {   // OF1: a resting body's bottom face carries its support's variance, on a copy of the frame
        resting = frame_in;
        add_bottom_face_variance(resting);
        fp = &resting;
    }
    const CountableFrame& frame = *fp;
    point_mix_.stage(frame.wall, frame.room_polygon);   // the mixture's wall component and outline, from the frame (cleared below)
    CylinderEngineModel m{this};
    (void)engine_.sanitize(m);
    rc::ai::engine::FrameLatents<4> fl = frame_latents(frame);
    // A point-free frame measures only as a LiDAR-only frame (as the box); otherwise it is predict-only.
    fl.lidar_measured = fl.lidar_measured and (fl.camera_measured or frame.lidar_only);
    if (params_.camera_visibility and frame.has_rays) view_origin_ = frame.cam_origin;   // the ray form, around the engine's update only
    const float fe = engine_.update(m, frame, fl);
    view_origin_.reset();
    point_mix_.clear();
    (void)engine_.sanitize(m);
    return fe;
}

double CylinderBelief::data_energy(const CylinderState& s_cam, const CylinderState& s_L, const CylinderState& s_th,
                                   const CountableFrame& f) const
{
    CylinderEngineModel m{const_cast<CylinderBelief*>(this)};
    return engine_.data_energy(m, s_cam, s_L, s_th, f, not f.points.empty(), lidar_measured(f, params_));
}

void CylinderBelief::accumulate_channels(const CylinderState& s_th, const CylinderState& s_cam, const CylinderState& s_L, const CountableFrame& f,
                                         Eigen::Matrix<float, 4, 4>& Id_cam, Eigen::Matrix<float, 4, 1>& bd_cam, Eigen::Matrix<float, 4, 4>& Id_L,
                                         Eigen::Matrix<float, 4, 1>& bd_L, Eigen::Matrix<float, 4, 4>& Id_th, Eigen::Matrix<float, 4, 1>& bd_th) const
{
    CylinderEngineModel m{const_cast<CylinderBelief*>(this)};
    engine_.accumulate_channels(m, s_th, s_cam, s_L, f, not f.points.empty(), lidar_measured(f, params_), Id_cam, bd_cam, Id_L, bd_L, Id_th, bd_th);
}

double CylinderBelief::containment_energy(const CylinderState& s, const CountableFrame& f) const
{
    CylinderEngineModel m{const_cast<CylinderBelief*>(this)};
    Mat4 I = Mat4::Zero();
    Vec4 g = Vec4::Zero();
    double E = 0.0;
    m.accumulate_containment(s, f, rc::ai::engine::WallOffset{}, I, g, &E);
    return E;
}
}   // namespace rc
