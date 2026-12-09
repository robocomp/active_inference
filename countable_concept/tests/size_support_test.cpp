// size_support_test — SF1: no size floor. The extents (H, w, h) are held positive by the class size prior and by the size's
// SUPPORT (an extent ≤ 0 is not a box; the solver treats such a candidate as off the model, J = +∞), never by a clamp. Before
// SF1 apply_constraints forced w, h, H ≥ 0.10 m, so a 0.07 × 0.09 m cup came out 0.10 × 0.10.
//   (1) a synthetic cup (truth ≠ the class prior mean) recovers its size within its posterior σ, on both engine paths
//       (the recursive-Laplace one and the persistent one), and the posterior σ is smaller than the prior's miss (so the
//       check discriminates: the prior mean, or the old 0.10 floor, would fail it);
//   (2) weak data (a handful of top points) leaves the size near the class prior, positive;
//   (3) junk data (a dense sliver of points on the box's mid-plane, inside it) never drives an extent ≤ 0, and every
//       iterate stays finite (measured: the camera model leaves interior points to the clutter component, the size holds);
//   (4) apply_constraints no longer touches a small positive extent; the support predicate rejects ≤ 0 and non-finite;
//   (5) the legacy write-back model (CountableModel::set_state, what the scene graph publishes) keeps the belief's size;
//   (6) the recursive-Laplace support hook on a 1-D toy whose data MAP is a negative extent: every iterate stays > 0 (it tends
//       to the boundary, the honest answer to data that put the MAP outside the support), and the hook-less control goes < 0.
// Run: ./size_support_test
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "countable_belief.h"
#include "countable_model.h"
#include "beam_fixture.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

// The cup: truth 0.07 (w, x) × 0.09 (h, y) × 0.08 (H) m at (1.0, 2.0), yaw 0. The class prior: a generic small object,
// 0.12 ± 0.05 m on every extent — the truth is 1–1.6 prior σ away, below the old 0.10 floor on every axis.
static constexpr float kCx = 1.0f, kCy = 2.0f, kW = 0.07f, kH = 0.09f, kHt = 0.08f;
static constexpr float kPriorM = 0.12f, kPriorStd = 0.05f;

static CountableBeliefParams cup_params(bool persistent)
{
    CountableBeliefParams p;
    p.prior_footprint_m = kPriorM; p.prior_footprint_std = kPriorStd;
    p.prior_depth_m     = kPriorM; p.prior_depth_std     = kPriorStd;
    p.prior_height_m    = kPriorM; p.prior_height_std    = kPriorStd;
    p.prior_pos_std     = 0.10f;
    p.sigma_base_m      = 0.005f;            // a close-range camera on a cup
    p.model_sigma_m     = 0.002f;
    p.common_mode_pos_std  = 0.003f;          // the shared errors at the object's scale
    p.common_mode_size_std = 0.003f;
    p.plaus_height_min  = 0.0f;
    p.persistent        = persistent;
    if (persistent) p.beam = rc::test::test_beam_config();
    return p;
}

static void add_face_grid(std::vector<Eigen::Vector3f>& pts, const Eigen::Vector3f& o, const Eigen::Vector3f& u,
                          const Eigen::Vector3f& v, int nu, int nv)
{
    for (int i = 0; i < nu; ++i) for (int j = 0; j < nv; ++j)
        pts.push_back(o + u * ((i + 0.5f) / nu) + v * ((j + 0.5f) / nv));
}

// Noise-free points on the four side faces and the top of the truth cup (an orbit around it).
static CountableFrame cup_frame(const CountableBeliefParams& p)
{
    CountableFrame f;
    const float x0 = kCx - 0.5f * kW, x1 = kCx + 0.5f * kW, y0 = kCy - 0.5f * kH, y1 = kCy + 0.5f * kH;
    const Eigen::Vector3f X(kW, 0, 0), Y(0, kH, 0), Z(0, 0, kHt);
    add_face_grid(f.points, {x0, y0, 0}, X, Z, 8, 8);    // front  (y = y0)
    add_face_grid(f.points, {x0, y1, 0}, X, Z, 8, 8);    // back   (y = y1)
    add_face_grid(f.points, {x0, y0, 0}, Y, Z, 8, 8);    // left   (x = x0)
    add_face_grid(f.points, {x1, y0, 0}, Y, Z, 8, 8);    // right  (x = x1)
    add_face_grid(f.points, {x0, y0, kHt}, X, Y, 8, 8);  // top
    const float s2 = p.sigma_base_m * p.sigma_base_m;
    f.R.assign(f.points.size(), s2);
    f.z_top_obs = kHt;
    return f;
}
static void stage_latents(CountableFrame& f, const CountableBeliefParams& p)
{
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.robot_xy = Eigen::Vector2f(kCx, kCy - 1.0f);
}
static CountableBelief seeded(const CountableBeliefParams& p)
{   // the birth seed at the class size, a little off the truth's centre
    return CountableBelief(CountableBeliefState{kCx + 0.01f, kCy - 0.01f, kPriorM, kPriorM, kPriorM, 0.0f}, p);
}

static bool positive_finite(const CountableBeliefState& s)
{ return std::isfinite(s.w) and std::isfinite(s.h) and std::isfinite(s.H) and s.w > 0.0f and s.h > 0.0f and s.H > 0.0f; }

// (1) the cup recovers its size within its posterior σ
static void cup_recovers(bool persistent)
{
    const auto p = cup_params(persistent);
    CountableBelief b = seeded(p);
    CountableFrame f = cup_frame(p);
    if (persistent) stage_latents(f, p);
    for (int k = 0; k < 30; ++k) b.update(f);
    const auto& s = b.state();
    const auto& S = b.covariance();
    const float sw = std::sqrt(S(3, 3)), sh = std::sqrt(S(4, 4)), sH = std::sqrt(S(2, 2));
    std::printf("  cup %-10s w %.4f±%.4f (truth %.2f)  h %.4f±%.4f (truth %.2f)  H %.4f±%.4f (truth %.2f)\n",
                persistent ? "persistent" : "legacy", s.w, sw, kW, s.h, sh, kH, s.H, sH, kHt);
    CHECK(positive_finite(s));
    CHECK(std::abs(s.w - kW) <= sw);
    CHECK(std::abs(s.h - kH) <= sh);
    CHECK(std::abs(s.H - kHt) <= sH);
    // discriminating: the posterior is narrower than the distance to the prior mean and to the old floor
    CHECK(sw < kPriorM - kW and sh < kPriorM - kH and sH < kPriorM - kHt);
    CHECK(sw < 0.10f - kW and sh < 0.10f - kH and sH < 0.10f - kHt);
}

// (2) weak data: three points on the top; the size stays near the class prior (within 2 prior σ) and positive
static void weak_data_stays_near_prior(bool persistent)
{
    const auto p = cup_params(persistent);
    CountableBelief b = seeded(p);
    CountableFrame f;
    for (int i = 0; i < 3; ++i) f.points.emplace_back(kCx - 0.01f + 0.01f * i, kCy, kPriorM);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    if (persistent) stage_latents(f, p);
    for (int k = 0; k < 30; ++k) { b.update(f); CHECK(positive_finite(b.state())); }
    const auto& s = b.state();
    std::printf("  weak %-10s w %.4f h %.4f H %.4f (prior %.2f ± %.2f)\n", persistent ? "persistent" : "legacy", s.w, s.h, s.H,
                kPriorM, kPriorStd);
    CHECK(std::abs(s.w - kPriorM) <= 2.0f * kPriorStd and std::abs(s.h - kPriorM) <= 2.0f * kPriorStd
          and std::abs(s.H - kPriorM) <= 2.0f * kPriorStd);
}

// (3) junk data: a dense sliver of points on the box's x mid-plane, at a tight R — read as a surface it would be a box of zero
// width. The size must stay a size (positive, finite) at every update.
static void junk_never_non_positive(bool persistent)
{
    auto p = cup_params(persistent);
    p.sigma_base_m = 0.001f;
    CountableBelief b = seeded(p);
    CountableFrame f;
    // inside the seed's y span and away from its top, so the x faces are every point's nearest surface (d = −w/2 each)
    add_face_grid(f.points, {kCx, kCy - 0.03f, 0.02f}, Eigen::Vector3f(0, 0.06f, 0), Eigen::Vector3f(0, 0, 0.06f), 30, 30);
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    if (persistent) stage_latents(f, p);
    float wmin = std::numeric_limits<float>::infinity();
    for (int k = 0; k < 60; ++k)
    {
        b.update(f);
        CHECK(positive_finite(b.state()));
        CHECK(b.covariance().allFinite());
        wmin = std::min(wmin, b.state().w);
    }
    std::printf("  junk %-10s w %.5f (min %.5f) h %.4f H %.4f\n", persistent ? "persistent" : "legacy", b.state().w, wmin,
                b.state().h, b.state().H);
}

// (6) the recursive-Laplace hook itself, on a 1-D toy: data whose MAP is a NEGATIVE extent (points at −0.5 against a prior at
// +1). With the support the GN halves each step that would leave (0, ∞) and every iterate is a size; without the hook the
// same model goes negative — the hook, not anything else, is what holds it.
struct ToyExtent
{
    struct State { float a = 1.0f; Eigen::Matrix<float, 1, 1> vec() const { return Eigen::Matrix<float, 1, 1>(a); }
                   static State from_vec(const Eigen::Matrix<float, 1, 1>& v) { return {v(0)}; } };
    struct Frame { std::vector<Eigen::Vector3f> points; std::vector<float> R; };
    int   gn_iters() const { return 6; }
    int   n_prims()  const { return 1; }
    float sigma2()   const { return 1e-4f; }
    float sdf_prim(const Eigen::Vector3f& p, const State& s, int) const { return p.x() - s.a; }
    Eigen::Matrix<float, 1, 1> sdf_jacobian(const Eigen::Vector3f&, const State&, int) const { return Eigen::Matrix<float, 1, 1>(-1.0f); }
    std::array<float, 2> responsibilities(const Eigen::Vector3f&, const State&, float) const { return {1.0f, 0.0f}; }
    void  apply_constraints(State&) const {}
    void  canonicalize(State&) const {}
    Eigen::Matrix<float, 1, 1> transition() const { return Eigen::Matrix<float, 1, 1>(1.0f); }
    Eigen::Matrix<float, 1, 1> process_noise_diag() const { return Eigen::Matrix<float, 1, 1>(0.0f); }
    Eigen::Matrix<float, 1, 1> prior_cov_diag() const { return Eigen::Matrix<float, 1, 1>(1.0f); }
    Eigen::Matrix<float, 1, 1> common_mode_inv_diag(const Frame&) const { return Eigen::Matrix<float, 1, 1>(1e6f); }
};
struct ToyExtentSupported : ToyExtent { bool in_support(const State& s) const { return std::isfinite(s.a) and s.a > 0.0f; } };
template <class M>
static float toy_run(bool& always_positive)
{
    M m; typename M::State s; Eigen::Matrix<float, 1, 1> Sig(1.0f), mu(1.0f);
    typename M::Frame f; for (int i = 0; i < 50; ++i) f.points.emplace_back(-0.5f, 0.0f, 0.0f);
    always_positive = true;
    for (int k = 0; k < 5; ++k) { rc::ai::update<1>(m, s, Sig, mu, f); always_positive = always_positive and s.a > 0.0f; }
    return s.a;
}

int main()
{
    {
        bool pos_s = false, pos_u = true;
        const float a_s = toy_run<ToyExtentSupported>(pos_s), a_u = toy_run<ToyExtent>(pos_u);
        std::printf("  toy: with support a %.3g (every iterate > 0: %d); without a %.3g\n", a_s, int(pos_s), a_u);
        CHECK(pos_s and std::isfinite(a_s));
        CHECK(a_u < 0.0f);   // the control: the same data takes a hook-less model negative
    }

    // (4) the constraint hook no longer floors; the support predicate is the size's domain, nothing more
    {
        const CountableBelief b(CountableBeliefState{0.0f, 0.0f, 0.5f, 0.5f, 0.5f, 0.0f}, cup_params(false));
        CountableBeliefState s{0.0f, 0.0f, 0.04f, 0.03f, 0.05f, 0.1f};
        b.apply_constraints(s);
        CHECK(s.H == 0.04f and s.w == 0.03f and s.h == 0.05f);
        CHECK(b.in_support(s));
        CHECK(not b.in_support(CountableBeliefState{0.0f, 0.0f, 0.5f, 0.0f, 0.5f, 0.0f}));
        CHECK(not b.in_support(CountableBeliefState{0.0f, 0.0f, 0.5f, 0.5f, -1e-6f, 0.0f}));
        CHECK(not b.in_support(CountableBeliefState{0.0f, 0.0f, -0.2f, 0.5f, 0.5f, 0.0f}));
        CHECK(not b.in_support(CountableBeliefState{0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.5f, 0.0f}));
    }
    // (5) the write-back model keeps a small size (what the scene graph publishes)
    {
        CountableState ms;
        ms.w = kW; ms.h = kH; ms.countable_height = kHt; ms.leg_length = kHt - CountableModel::TOP_THICKNESS;
        CountableModel m(ms, CountableModelParams{});
        m.set_state(ms);
        CHECK(m.state().w == kW and m.state().h == kH and m.state().countable_height == kHt);
    }
    for (bool persistent : {false, true})
    {
        cup_recovers(persistent);
        weak_data_stays_near_prior(persistent);
        junk_never_non_positive(persistent);
    }
    std::printf(bad ? "size_support_test: %d FAILED\n" : "size_support_test: OK\n", bad);
    return bad != 0;
}
