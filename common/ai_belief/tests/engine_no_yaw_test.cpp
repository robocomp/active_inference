// engine_no_yaw_test — a model with kYaw = −1 (no yaw DOF, e.g. the cylinder) under the outlier volatility, and the optional model
// LiDAR hook (HasBeamHook, persistent_engine.h). The hook adds a known quadratic E = ½ Σ (θ_i − 1)² (curvature I, b = −grad), so:
//   - the outlier branch must not write Mo(kYaw) out of bounds (it did, unguarded; ASan / Eigen assert);
//   - θ → 1 proves the hook's energy and information entered the GN build and its acceptance energy;
//   - the gap-ray count is 0 with the hook.
// Built on the toy model (toy_model.h) as a variant; the toy model itself is unchanged. Run: ./engine_no_yaw_test
#include <cmath>
#include <cstdio>

#include "toy_model.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

struct NoYawHook : toy::ToyBox
{
    static constexpr int kYaw = -1;
    rc::ai::engine::VolatilityConfig volatility() const
    {
        rc::ai::engine::VolatilityConfig v;
        v.outlier_rate = 0.1;
        v.outlier_spread_m = 0.5;
        return v;
    }
    // Same convention as BeamChannel::accumulate: E += energy; I += W; b += −grad.
    void beam_accumulate(const State& s, const Frame&, MatN* I, VecN* b, double* E) const
    {
        const VecN d = s.vec() - VecN::Ones();
        if (E) *E += 0.5 * double(d.squaredNorm());
        if (I and b) { *I += MatN::Identity(); *b -= d; }
    }
};

int main()
{
    using Engine = rc::ai::engine::PersistentEngine<NoYawHook>;
    static_assert(rc::ai::engine::PersistentModel<NoYawHook>);
    static_assert(rc::ai::engine::HasBeamHook<NoYawHook>);
    static_assert(not rc::ai::engine::HasBeamHook<toy::ToyBox>);

    NoYawHook m;
    m.s = toy::ToyState{0.4f, 0.2f, 0.7f, 0.5f, 0.6f, 0.3f};
    m.prior_mean.setZero();
    m.prior_diag = NoYawHook::VecN::Constant(1.0e6f);   // a vague prior: the hook's information decides
    m.Sigma = m.prior_diag.asDiagonal();

    rc::ai::engine::FrameLatents<6> fl;
    fl.rho_cam.fill(1.0f);  fl.sig2_cam.fill(1e-4f);
    fl.rho_L.fill(1.0f);    fl.sig2_L.fill(1e-4f);
    fl.rho_chain = 1.0f;
    fl.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 1e-4).asDiagonal();
    fl.robot_xy = {0.0f, 0.0f};
    fl.camera_measured = false;
    fl.lidar_measured  = true;

    Engine eng;
    const auto f = toy::make_frame({}, {});
    for (int t = 0; t < 5; ++t) eng.update(m, f, fl);

    const NoYawHook::VecN th = m.s.vec();
    for (int k = 0; k < 6; ++k) std::printf("theta[%d] = %.6f\n", k, th(k));
    CHECK(th.allFinite() and eng.P().allFinite());
    CHECK((th - NoYawHook::VecN::Ones()).cwiseAbs().maxCoeff() < 1e-3);
    CHECK(eng.last_gap_rays() == 0);

    std::printf(bad ? "FAILED\n" : "OK\n");
    return bad ? 1 : 0;
}
