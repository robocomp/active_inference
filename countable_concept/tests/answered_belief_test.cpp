// Ask when unsure, step 2 (spec 2026-12-27): a DOF the person has answered is held by the belief. The object is an armchair 1.05 x 1.00
// seen by the sofa's belief (prior 1.95 x 0.92). Run: ./answered_belief_test
#include <cmath>
#include <cstdio>
#include <limits>
#include "countable_belief.h"

using namespace rc;
static int fails = 0;
static void check(bool ok, const char* what) { std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what); fails += not ok; }
namespace
{
constexpr float kW = 1.05f, kD = 1.00f, kH = 0.85f, kVar = 0.05f * 0.05f / 12.0f;
CountableBeliefParams params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = 1.95f; p.prior_footprint_std = 0.35f; p.prior_depth_m = 0.92f; p.prior_depth_std = 0.08f;
    p.prior_height_m = 0.85f; p.prior_height_std = 0.07f; p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.volatility_infer = true; p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;
    p.persistent = true;
    return p;
}
CountableBelief make(CountableBeliefParams p = params()) { return CountableBelief(CountableBeliefState{0.1f, 0.1f, 0.85f, 1.95f, 0.92f, 0.05f}, p); }
// the front (-y) and left (-x) faces of a w x d box at the origin
CountableFrame frame(float w = kW, float d = kD)
{
    CountableFrame f;
    for (int i = 0; i < 14; ++i) for (int j = 0; j < 8; ++j) f.points.emplace_back(-0.5f * w + w * (i + 0.5f) / 14, -0.5f * d, kH * (j + 0.5f) / 8);
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 8; ++j) f.points.emplace_back(-0.5f * w, -0.5f * d + d * (i + 0.5f) / 10, kH * (j + 0.5f) / 8);
    f.R.assign(f.points.size(), 0.03f * 0.03f);
    f.z_top_obs = kH;
    const auto p = params();
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std, yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy}; f.sig2_L = f.sig2_cam;
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(0.9f); f.rho_L.fill(0.9f); f.rho_chain = 0.9f; f.robot_xy = {-1.5f, -2.0f};
    return f;
}
bool held(const CountableBelief& b, int dof, float value, float var)
{ return std::abs(b.state().vec()(dof) - value) < 1e-5f and std::abs(b.covariance()(dof, dof) / var - 1.0f) < 1e-3f; }
}

int main()
{
    {
        CountableBelief b = make();
        for (int k = 0; k < 5; ++k) b.update(frame(1.90f));                  // wrong masks: the belief is wide and sure of it
        check(not b.confirmed(3) and b.confirm(3, kW, kVar) and b.confirmed(3), "a width can be confirmed");
        check(held(b, 3, kW, kVar), "the width is the stated one at once");
        const float cx0 = b.state().cx;
        bool ok = true;
        for (int k = 0; k < 500; ++k) { b.predict(); b.update(frame(1.90f)); ok = ok and held(b, 3, kW, kVar); }
        check(ok, "500 updates and predicts of contradicting masks do not move it, nor its variance");
        check(b.last_against(3) > 5.0, "what they say against it is reported");
        for (int k = 0; k < 50; ++k) { auto f = frame(); for (auto& p : f.points) p.x() += 0.10f; b.update(f); }
        check(std::abs(b.state().cx - cx0) > 0.02f and held(b, 3, kW, kVar), "the centre still follows the data");
        for (int k = 0; k < 20; ++k) b.update(frame());
        check(b.last_against(3) < 1.0, "agreeing masks do not argue against it");
        CountableBelief e = make();                                          // the class's own pull towards 1.95 is no evidence against 1.05
        for (int k = 0; k < 5; ++k) e.update(frame());
        e.confirm(3, kW, kVar);
        bool quiet = true;
        for (int k = 0; k < 30; ++k) { e.update(frame()); quiet = quiet and e.last_against(3) < 1.0; }
        check(quiet, "right masks from the first look on do not argue against a right answer");
        b.release(3);
        for (int k = 0; k < 50; ++k) b.update(frame(1.60f));
        check(not b.confirmed(3) and not held(b, 3, kW, kVar), "released: it is estimated again");
    }
    {
        CountableBelief b = make();
        for (int k = 0; k < 5; ++k) b.update(frame());
        b.confirm(3, kW, kVar); b.confirm(4, kD, kVar);
        b.joint_covariance_for_test()(0, 0) = std::numeric_limits<double>::quiet_NaN();
        b.predict();
        check(held(b, 3, kW, kVar) and held(b, 4, kD, kVar), "a re-seed from the prior keeps the answers");
        b.update(frame());
        check(held(b, 3, kW, kVar) and held(b, 4, kD, kVar), "... and so does the first update after it");
    }
    {   // two answers on correlated sides: the second must not shift the first
        CountableBelief b = make();
        for (int k = 0; k < 5; ++k) b.update(frame(1.90f));
        auto P = b.joint_covariance_for_test();
        P(3, 4) = P(4, 3) = 0.6 * std::sqrt(P(3, 3) * P(4, 4));
        b.confirm(3, kW, kVar);
        b.confirm(4, kD, kVar);
        check(held(b, 3, kW, kVar) and held(b, 4, kD, kVar), "two correlated sides are both held as stated");
    }
    {
        CountableBelief b = make();                                          // the survivor of a merge, not yet measured
        b.confirm(3, kW, kVar);
        b.update(frame(1.90f));
        check(held(b, 3, kW, kVar), "an answer given before the first update survives it");
    }
    {
        CountableBelief b = make();
        for (int k = 0; k < 5; ++k) b.update(frame());
        b.confirm(3, kW, kVar);
        const float yaw = b.state().yaw;
        b.apply_mode_rotation_for_test(1);
        check(b.confirmed(4) and not b.confirmed(3) and held(b, 4, kW, kVar), "a quarter turn: the answer follows its side of the box");
        for (int k = 0; k < 20; ++k) b.update(frame());
        check(b.confirmed(4) and held(b, 4, kW, kVar) and std::abs(std::remainder(b.state().yaw - yaw - float(M_PI_2), 2 * float(M_PI))) < 0.3f, "... and stays there");
        CountableBelief c = make();
        for (int k = 0; k < 5; ++k) c.update(frame());
        c.confirm(5, c.state().yaw, 0.01f);
        const float y0 = c.state().yaw;
        c.apply_mode_rotation_for_test(1);
        c.update(frame());
        check(std::abs(std::remainder(c.state().yaw - y0 - float(M_PI_2), 2 * float(M_PI))) < 1e-4f, "a confirmed yaw turns with the relabelling");
    }
    {
        auto p = params(); p.persistent = false;
        CountableBelief b = make(p);
        check(not b.confirm(3, kW, kVar) and not b.confirmed(3), "a belief off the persistent path refuses");
        CountableBelief c = make();
        check(not c.confirm(3, std::numeric_limits<double>::quiet_NaN(), kVar) and not c.confirm(3, kW, 0.0) and not c.confirm(6, kW, kVar), "nonsense is refused");
    }
    return fails ? 1 : 0;
}
