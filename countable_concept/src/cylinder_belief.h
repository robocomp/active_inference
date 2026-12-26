// cylinder_belief.h — a vertical cylinder on the shared persistent engine (spec 2026-12-23-cylinder-primitive, Task 5).
//
// State θ = (cx, cy, H, r): four DOFs, no yaw. H is the top, under the class's vertical span (floor [0, H], resting [base, H],
// hanging [H − e, H]); r the radius. The box's six-DOF belief (CountableBelief) is untouched; this is its own model and belief over
// the same CountableFrame / CountableBeliefParams, the same camera point mixture (rc::PointMixture), the same engine.
//
//   camera points   the mixture's box term is the cylinder's: the SDF (prim::sdf), or — with params.camera_visibility and a frame that
//                   has rays — the RANGE form of the box (EC1): the residual t − ρ on the ray's entry and the silhouette margin m as the
//                   weight's second Gauss-Newton term, from prim::ray_entry.
//                   · On a MISS the ray form still uses hit.t and hit.m (as the box does). STATED: for a cylinder t on a miss is the
//                     ray's closest approach to the axis line in xy, which JUMPS where the line leaves through a cap rim (primitive.h);
//                     the weight Φ(m/σ_lat) → 0 there, so the point's box density vanishes with it.
//                   · A camera origin INSIDE the solid cannot happen for a real camera; if it does the ray form is not used for that
//                     point (the SDF form is: a range along a ray that starts inside is not a measurement of the surface).
//   camera extras   the top anchor on H only. NO depth_unobs_precision boost: a cylinder's depth equals its width, nothing is hidden.
//   LiDAR           the model's own channel (the engine's beam_accumulate hook): accumulate_beam_rays_convex<Cyl, 4>.
//   θ-only          room containment through the support function (the disc stays inside the room polygon, or the staged half-plane).
//                   No wall-attachment prior (the bottle card declares none), no room axis, no flush/parallel: there is no yaw.
//   NI1             ni_part(): the disc as a rounded PartBox, so rc::interp::penetration works unchanged.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include <Eigen/Dense>

#include "countable_belief.h"
#include "countable_containment.h"
#include "countable_interpenetration.h"
#include "../../common/ai_belief/beam_convex.h"
#include "../../common/ai_belief/persistent_engine.h"
#include "../../common/ai_belief/primitive.h"

namespace rc
{
struct CylinderState
{
    float cx = 0.0f, cy = 0.0f, H = 0.0f, r = 0.0f;
    Eigen::Matrix<float, 4, 1> vec() const { return (Eigen::Matrix<float, 4, 1>() << cx, cy, H, r).finished(); }
    static CylinderState from_vec(const Eigen::Matrix<float, 4, 1>& v) { return {v(0), v(1), v(2), v(3)}; }
};

// NI1's disc: the cylinder as a rounded part (outer half extents = ρ = r, so the box [±r]² contains it; z0 the support base).
inline rc::interp::PartBox ni_part(const CylinderState& s, double z0)
{
    rc::interp::PartBox b;
    b.c = Eigen::Vector2d(double(s.cx), double(s.cy));
    b.yaw = 0.0;
    b.hw = b.hh = double(s.r);
    b.z0 = z0;
    b.z1 = double(s.H);
    b.rho = double(s.r);
    b.pd = 0.0;
    return b;
}

class CylinderBelief;

struct CylinderEngineModel
{
    static constexpr int N = 4;
    static constexpr int kYaw = -1;                 // θ = [cx, cy, H, r]: no angle
    static constexpr int kHeight = 2;               // H: the DOF the LiDAR's top-grazing ring decorrelates
    static constexpr int kProportions = 0;
    using State = CylinderState;
    using Frame = CountableFrame;
    using Mat4 = Eigen::Matrix<float, 4, 4>;
    using Vec4 = Eigen::Matrix<float, 4, 1>;

    CylinderBelief* b = nullptr;

    // camera points
    float sdf_prim(const Eigen::Vector3f& p, const State& s, int prim) const;
    Vec4  sdf_jacobian(const Eigen::Vector3f& p, const State& s, int prim) const;
    std::array<float, 3> responsibilities(const Eigen::Vector3f& p, const State& s, float R) const;
    int    n_prims() const { return 1; }
    float  sigma2() const;
    double point_energy(const Eigen::Vector3f& p, const State& s, float R) const;
    // the weight's second GN term of the ray form (persistent_engine.h point_aux); false in the SDF form
    template <class P>
    bool point_aux(const Eigen::Vector3f& p, const State& s, int prim, float& e, Vec4& J, P& Jq) const;
    // the θ-only channel: nothing here (the top anchor is the camera's; containment has its own hook)
    void accumulate_extra(const State&, const Frame&, Mat4&, Vec4&, double* = nullptr) const {}
    void accumulate_camera_extra(const State& s, const Frame& f, Mat4& Id, Vec4& bd, double* E) const;
    void accumulate_containment(const State& s, const Frame& f, const rc::ai::engine::WallOffset& wo, Mat4& Id, Vec4& bd, double* E) const;
    // the LiDAR channel: the model's own (the engine prefers it); the box-shaped hooks below exist for the concept and the offer path
    void beam_accumulate(const State& s_L, const Frame& f, Mat4* I, Vec4* b_, double* E) const;
    std::vector<rc::ai::beam::BeamPart> beam_parts(const State&) const { return {}; }
    const rc::ai::beam::BeamRays& beam_rays(const Frame& f) const { return f.beam; }
    const rc::ai::beam::BeamConfig& beam_config() const;
    // a robot pose error (δx, δy, δψ) moves (cx, cy) by the box's lever rows; H and r do not move
    Eigen::Matrix<double, 4, 3> chain_jacobian(const State&, const Eigen::Vector2f& lever) const
    {
        Eigen::Matrix<double, 4, 3> B = Eigen::Matrix<double, 4, 3>::Zero();
        B.topRows<2>() = rc::ai::view::chain_B(lever).topRows<2>();
        return B;
    }
    void apply_constraints(State&) const {}
    bool in_support(const State& s) const;
    void canonicalize(State&) const {}
    Vec4 shape_spread() const;
    Vec4 prior_cov_diag() const;
    Vec4 process_noise_diag() const;
    Vec4 jump_var() const;
    double jump_prob() const;
    rc::ai::engine::VolatilityConfig volatility() const;
    rc::ai::engine::SolverConfig solver() const;
    Eigen::Matrix<double, 4, 1> class_prior_mean(const State& seed, const Frame& f) const;
    const State& state() const;
    void set_state(const State& s);
    Mat4 covariance() const;
    void set_covariance(const Mat4& S);
};

class CylinderBelief
{
public:
    static constexpr int N = 4;
    using Engine = rc::ai::engine::PersistentEngine<CylinderEngineModel>;
    using State = CylinderState;
    using Frame = CountableFrame;

    CylinderBelief(const CylinderState& s, const CountableBeliefParams& p) : state_(s), params_(p)
    {
        Sigma_.setZero();
        Sigma_.diagonal() = CylinderEngineModel{this}.prior_cov_diag();
    }

    float update(const CountableFrame& frame);
    // J = the data's energy at the channels' states (replay's joint solve; the box's persistent_data_energy): outside an update, so
    // the camera is scored by the SDF form, as the box's is (no staged origin).
    double data_energy(const CylinderState& s_cam, const CylinderState& s_L, const CylinderState& s_th, const CountableFrame& f) const;
    // The replay's joint solve is written once over the belief type (box / cylinder): the box's name for the same energy, and the engine's
    // per-channel information (Gauss-Newton metric; the energy's own gradient comes from central differences there).
    double persistent_data_energy(const CylinderState& s_cam, const CylinderState& s_L, const CylinderState& s_th, const CountableFrame& f) const
    { return data_energy(s_cam, s_L, s_th, f); }
    void accumulate_channels(const CylinderState& s_th, const CylinderState& s_cam, const CylinderState& s_L, const CountableFrame& f,
                             Eigen::Matrix<float, 4, 4>& Id_cam, Eigen::Matrix<float, 4, 1>& bd_cam, Eigen::Matrix<float, 4, 4>& Id_L,
                             Eigen::Matrix<float, 4, 1>& bd_L, Eigen::Matrix<float, 4, 4>& Id_th, Eigen::Matrix<float, 4, 1>& bd_th) const;
    // the containment term's energy alone at a state (0 on the legal side)
    double containment_energy(const CylinderState& s, const CountableFrame& f) const;

    const CylinderState& state() const { return state_; }
    Eigen::Matrix<float, 4, 4> covariance() const { return Sigma_; }
    const CountableBeliefParams& params() const { return params_; }
    const Engine& engine() const { return engine_; }
    rc::ai::engine::FrameLatents<4> frame_latents(const CountableFrame& f) const;

private:
    friend struct CylinderEngineModel;
    rc::ai::prim::Cyl cyl_of(const CylinderState& s) const;
    Eigen::Matrix<double, 5, 4> J_of() const;   // p = (cx, cy, z0, z1, r)  ←  θ
    // the point's range form (t, m and their θ-gradients) when staged and usable; false ⇒ the SDF form
    bool ray_form(const Eigen::Vector3f& p, const CylinderState& s, double& t, double& m, Eigen::Matrix<double, 4, 1>* dt,
                  Eigen::Matrix<double, 4, 1>* dm) const;
    double sigma_lat(const Eigen::Vector3f& p) const { return double(params_.pixel_sigma_over_f) * double((p - *view_origin_).norm()); }
    void add_bottom_face_variance(CountableFrame& f) const;

    CylinderState state_;
    Eigen::Matrix<float, 4, 4> Sigma_ = Eigen::Matrix<float, 4, 4>::Zero();
    CountableBeliefParams params_;
    rc::PointMixture point_mix_;
    std::optional<Eigen::Vector3f> view_origin_;   // staged around the engine's update only (EC1 as the box)
    Engine engine_;
};
}   // namespace rc
