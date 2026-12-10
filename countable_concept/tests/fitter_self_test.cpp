// fitter_self_test — BB2 review I1: the fitter's own code, compiled and run under ctest (it ran only at agent startup before).
//  (a) CountableFitter::self_test(): the timing model's physics, the continuous frame weight, the update gate, the gated hold, and
//      the fitter's other startup checks.
//  (b) CountableFitter::frame_weight equals the harness's weight (motion_weight_reference.h, written from the physics, which
//      motion_weight_test's NEW engine births with) on a grid of camera twists and object positions — on BOTH sides of the retired
//      0.35 radius. Putting a binary moving-frame gate back into the fitter (a moving, off-centre frame → 0) turns this red.
//  (c) GF1: there is no update gate (CountableFitter::update_gated is gone): a fast, off-centre frame carries motion variance (the old
//      confirm-only rule on the update); with Model.BB2ContinuousUpdate it updates; truncation gates both.
#include <cmath>
#include <cstdio>
#include "countable_fitter.h"
#include "motion_weight_reference.h"

static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main()
{
    CHECK(rc::CountableFitter::self_test());

    rc::CountableConfig cfg;
    rc::CountableFitter f(nullptr, nullptr, cfg, nullptr, nullptr);
    const float s = cfg.lidar_measures_on_gated ? rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM
                                                : cfg.ai2_common_mode_pos_std * cfg.ai2_common_mode_pos_std;
    const Eigen::Vector3f cam(1.0f, -2.0f, 0.945f);
    // the timing std the weight carries: the jitter about a run's mean and the run means' spread, added in variance (review N4)
    const float tau_eff = std::sqrt(rc::motion_cm::kZedMaskJitterS * rc::motion_cm::kZedMaskJitterS
                                    + rc::motion_cm::kZedMaskLagRunStdS * rc::motion_cm::kZedMaskLagRunStdS);
    int n = 0, moving_offcentre = 0;
    double max_err = 0.0;
    for (const float speed : {0.0f, 0.05f, 0.3f, 0.55f, 1.0f})
        for (const float heading : {0.0f, 1.0f, 2.5f})
            for (const float wz : {0.0f, -0.4f, 0.94f})
                for (const float bearing : {-0.9f, -0.5f, -0.2f, 0.0f, 0.3f, 0.6f, 0.9f})   // centroid radius ≈ |tan(bearing)|
                    for (const float range : {0.8f, 1.5f, 3.0f, 6.0f})
                    {
                        const Eigen::Vector3f v(speed * std::cos(heading), speed * std::sin(heading), 0.0f);
                        f.set_ego_motion({v, wz}, cam);
                        rc::MaskIngestor::MaskSlice sl;
                        sl.trunc_frac = 0.0f; sl.centroid_in_target = true;
                        sl.centroid = cam + Eigen::Vector3f(range * std::cos(heading + bearing), range * std::sin(heading + bearing), -0.4f);
                        sl.centroid_radius = std::abs(std::tan(bearing));
                        const float w_fit = f.frame_weight(sl);
                        const float w_ref = motion_weight_reference::weight(v.head<2>(), wz, (sl.centroid - cam).head<2>(),
                                                                            tau_eff, s, false);
                        max_err = std::max(max_err, double(std::abs(w_fit - w_ref)));
                        CHECK(std::abs(w_fit - w_ref) <= 1e-5f);
                        if ((speed > 0.0f or wz != 0.0f) and sl.centroid_radius > 0.35f) ++moving_offcentre;
                        ++n;
                    }
    std::printf("frame_weight vs reference: %d cases (%d moving and off-centre beyond the retired 0.35), max |diff| %.2e\n", n,
                moving_offcentre, max_err);

    {   // review M-e: a point-free slice's camera-frame centroid is never read as a room point. Without a room_T_zed (this test
        // fitter has no projection) the lever is the camera itself: the weight is the reference's at a zero lever.
        f.set_ego_motion({Eigen::Vector3f(0.4f, 0.1f, 0.0f), 0.7f}, cam);
        rc::MaskIngestor::MaskSlice sl;
        sl.trunc_frac = 0.0f; sl.centroid_in_target = false;
        sl.centroid = Eigen::Vector3f(0.3f, 2.0f, 0.1f);   // camera-frame numbers
        const float w_ref = motion_weight_reference::weight(Eigen::Vector2f(0.4f, 0.1f), 0.7f, Eigen::Vector2f::Zero(), tau_eff, s,
                                                            false);
        CHECK(std::abs(f.frame_weight(sl) - w_ref) <= 1e-6f);
    }

    // GF1: no update gate. A moving frame's ego-motion smear is variance in the update, not a reason to skip it; a truncated
    // mask does not zero a birth weight; a clipped mask censors the observed top.
    rc::CountableInstance inst;
    inst.last_trunc_frac = 0.0f; inst.last_centroid_radius = 0.9f; inst.last_motion_dotd = 3.0f;
    f.set_ego_motion({Eigen::Vector3f(1.0f, 0.0f, 0.0f), 1.0f}, cam);
    const auto ev = f.ego_motion_variances(inst);
    CHECK(ev.pos_x > 0.0f and ev.size > 0.0f and ev.yaw > 0.0f);        // the smear is modelled as variance
    {
        rc::MaskIngestor::MaskSlice sl;
        sl.centroid_in_target = true; sl.centroid = cam + Eigen::Vector3f(0.0f, 2.0f, -0.4f);
        sl.trunc_frac = 0.0f; const float w0 = f.frame_weight(sl);
        sl.trunc_frac = 0.9f; const float w1 = f.frame_weight(sl);
        CHECK(w0 > 0.0f and w1 == w0);                                  // truncation is not a zero
    }
    CHECK(rc::CountableFitter::top_censor(0.0f) == 0.0f and rc::CountableFitter::top_censor(0.3f) == 1.0f);

    std::printf(bad ? "fitter_self_test FAILED (%d)\n" : "fitter_self_test OK\n", bad);
    return bad ? 1 : 0;
}
