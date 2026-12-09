// existence_look_info_test — EG1: a look's existence value is I(E;Y), not a constant verification floor.
//   1. rc::exist::look_existence_information against a brute-force Bayes sum, H(p) − Σ_y P(y)·H(P(E | y)), over a (p, P(detect),
//      clutter) grid; bounded by ln 2; 0 at P(detect) = 0; → 0 as p → 0 or 1; maximal near p = 0.5 at high P(detect).
//   2. Through the countable planner (the real EpistemicPlanner on the golden nightstand belief of gain_query_test): the
//      published gain carries I(E;Y) at the chosen face's P(detect); after ONE successful look (a detection integrated into the
//      existence belief, the same mask_evidence the silhouette channel uses) the gain of that object is STRICTLY lower — both a
//      fresh plan and the held proposal re-priced by refresh_existence (the engine path's offer cache).
//   3. Two objects with different P(exists) and different P(detect) get different gains (no tie at a floor).
//   4. The shared plan_countable: with no existence the result is bit-identical to the plan without the term.
// Run: LANG=es_ES.UTF-8 ./existence_look_info_test
#include <bit>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <numbers>

#include "countable_belief.h"
#include "epistemic_planner.h"
#include "beam_fixture.h"
#include "../../common/existence_belief/existence_belief.h"
#include "../../common/existence_belief/existence_information.h"

using namespace rc;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

namespace
{
// The brute force: enumerate E ∈ {0,1} and Y ∈ {0,1}, Bayes for each y, and the expected posterior entropy. long double.
long double H(long double q) { long double h = 0; if (q > 0) h -= q * std::log(q); if (q < 1) h -= (1 - q) * std::log(1 - q); return h; }
long double brute(long double p, long double pd, long double pf)
{
    const long double py1_e1 = 1 - (1 - pd) * (1 - pf);   // the detector resolves it, or clutter fires anyway
    const long double py1_e0 = pf;                         // only clutter
    long double expected_post = 0;
    for (int y = 0; y < 2; ++y)
    {
        const long double l1 = y ? py1_e1 : 1 - py1_e1, l0 = y ? py1_e0 : 1 - py1_e0;
        const long double py = p * l1 + (1 - p) * l0;
        if (py <= 0) continue;
        expected_post += py * H(p * l1 / py);
    }
    return H(p) - expected_post;
}

// gain_query_test's golden nightstand fixture (persistent path), parked 1.5 m in front.
constexpr float tx = 0.30f, ty = -0.255f, tH = 0.62f, tw = 0.51f;
const Eigen::Vector2f kRobot(tx, ty - 1.5f);
CountableBeliefParams params()
{
    CountableBeliefParams p;
    p.prior_footprint_m = 0.51f; p.prior_footprint_std = 0.06f; p.prior_height_m = 0.62f; p.prior_height_std = 0.10f;
    p.plaus_height_min = 0.40f; p.plaus_height_soft = 0.08f;
    p.wall_flush_prior = 0.90f;
    p.room_axis_std    = 3.0f * 0.017453293f;
    p.volatility_infer = true;
    p.move_rate_per_day = 0.011f; p.move_scale_m = 0.3f; p.move_scale_rad = 0.5f;
    p.persistent       = true;
    p.beam             = rc::test::test_beam_config();
    return p;
}
CountableFrame camera_frame()
{
    CountableFrame f;
    for (int i = 0; i < 12; ++i) for (int j = 0; j < 10; ++j)
        f.points.emplace_back(tx - 0.5f * tw + tw * (i + 0.5f) / 12.0f, ty - 0.5f * tw, tH * (j + 0.5f) / 10.0f);
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 10; ++j)
        f.points.emplace_back(tx - 0.5f * tw, ty - 0.5f * tw + tw * (i + 0.5f) / 8.0f, tH * (j + 0.5f) / 10.0f);
    const CountableBeliefParams p = params();
    f.R.assign(f.points.size(), p.sigma_base_m * p.sigma_base_m);
    f.z_top_obs = tH;
    const float pp = p.common_mode_pos_std * p.common_mode_pos_std, ss = p.common_mode_size_std * p.common_mode_size_std,
                yy = p.common_mode_yaw_std * p.common_mode_yaw_std;
    f.sig2_cam = {pp, pp, ss, ss, ss, yy};
    f.sig2_L   = {pp, pp, ss, ss, ss, yy};
    f.sigma_pose = Eigen::Vector3d(1e-4, 1e-4, 0.0).asDiagonal();
    f.rho_cam.fill(1.0f); f.rho_L.fill(1.0f); f.rho_chain = 1.0f;
    f.robot_xy = kRobot;
    return f;
}
float sigmoid(float L) { return 1.0f / (1.0f + std::exp(-L)); }
}

int main()
{
    std::setlocale(LC_ALL, "es_ES.UTF-8");   // the agents run under it (CLAUDE.md)
    constexpr float kLn2 = std::numbers::ln2_v<float>;

    // ── 1. the information term ───────────────────────────────────────────────────────────────────────────────
    {
        double worst = 0.0;
        for (const float p : {0.001f, 0.02f, 0.1f, 0.3f, 0.5f, 0.6f, 0.7f, 0.9f, 0.98f, 0.999f})
            for (const float pd : {0.0f, 0.01f, 0.1f, 0.35f, 0.5f, 0.9f, 0.97f, 1.0f})
                for (const float pf : {0.0f, 0.05f, 0.2f})
                {
                    const float i = exist::look_existence_information(p, pd, pf);
                    worst = std::max(worst, std::abs(static_cast<double>(i) - static_cast<double>(brute(p, pd, pf))));
                    CHECK(i >= 0.0f and i <= kLn2 + 1e-6f);
                    CHECK(i <= static_cast<float>(H(p)) + 1e-6f);   // a look cannot remove more than the entropy there is
                }
        std::printf("1. brute force: max |I - sum| = %.3g nats over 240 (p, P(detect), clutter) points\n", worst);
        CHECK(worst < 1e-6);
        // zero where the face cannot resolve the object, at any p and any clutter rate
        for (const float p : {0.1f, 0.5f, 0.9f}) for (const float pf : {0.0f, 0.05f, 0.2f})
            CHECK(exist::look_existence_information(p, 0.0f, pf) == 0.0f);
        // → 0 as existence settles
        CHECK(exist::look_existence_information(1e-4f, 0.97f, 0.05f) < 1e-3f);
        CHECK(exist::look_existence_information(1.0f - 1e-4f, 0.97f, 0.05f) < 1e-3f);
        CHECK(exist::look_existence_information(0.0f, 0.97f, 0.05f) == 0.0f and exist::look_existence_information(1.0f, 0.97f, 0.05f) == 0.0f);
        // maximal near p = 0.5 at high P(detect): argmax over a fine p grid
        float best_p = 0.0f, best_i = -1.0f;
        for (int k = 1; k < 1000; ++k)
        {
            const float p = k / 1000.0f, i = exist::look_existence_information(p, 0.97f, 0.05f);
            if (i > best_i) { best_i = i; best_p = p; }
        }
        std::printf("   argmax_p I(p, P(detect) .97, clutter .05) = %.3f (I = %.4f nats, ln 2 = %.4f)\n", best_p, best_i, kLn2);
        CHECK(std::abs(best_p - 0.5f) < 0.05f);
        CHECK(best_i > 0.5f and best_i <= kLn2);
        CHECK(std::abs(exist::look_existence_information(0.5f, 1.0f, 0.0f) - kLn2) < 1e-6f);   // a perfect look at p = .5: one bit
        // monotone in P(detect): a more reliable look tells more
        float prev = -1.0f;
        for (const float pd : {0.0f, 0.1f, 0.3f, 0.6f, 0.9f, 1.0f})
        {
            const float i = exist::look_existence_information(0.6f, pd, 0.05f);
            CHECK(i > prev);
            prev = i;
        }
    }

    // ── 2. the real planner: the published gain falls after a successful look ─────────────────────────────────
    CountableBelief b(CountableBeliefState{tx + 0.05f, ty - 0.04f, tH + 0.03f, tw, tw, 0.0f}, params());
    b.set_room_interior(Eigen::Vector2f(0.0f, -3.0f));
    const CountableFrame f = camera_frame();
    for (int k = 0; k < 20; ++k) b.update(f);
    rc::nbv::Sensor cam;
    cam.hfov_rad = 1.92f; cam.vfov_rad = 1.18f; cam.height_m = 0.98f;
    EpistemicPlanner planner;
    constexpr float kClutter = 0.05f;   // Model.ExistenceClutterProb in every countable config

    exist::ExistenceBelief ex(std::log(0.6f / 0.4f));   // a remembered, not yet seen object: P(exists) 0.6
    const float p0 = sigmoid(ex.logodds());
    const EpistemicProposal shape_only = planner.compute(b, 0.0f, params().sigma_base_m, cam);
    const EpistemicProposal before = planner.compute(b, 0.0f, params().sigma_base_m, cam, {}, {}, std::nullopt, nullptr,
                                                     exist::ExistenceLook{p0, kClutter});
    CHECK(shape_only.valid and before.valid);
    if (before.valid and shape_only.valid)
    {
        const float i_best = exist::look_existence_information(p0, before.chosen_p_detect, kClutter);
        std::printf("2. before: P(exists) %.3f, P(detect) %.3f, shape gain %.4f, published gain %.4f (existence %.4f)\n", p0,
                    before.chosen_p_detect, shape_only.epistemic_gain, before.epistemic_gain, before.existence_nats);
        CHECK(before.existence_nats == i_best);
        CHECK(before.existence_nats > 0.0f and before.existence_nats <= kLn2);
        // the countable engine bids no shape (useful = 0, "no consumer, no bid"): the gain IS the existence term — not 5
        CHECK(shape_only.epistemic_gain == 0.0f);
        CHECK(before.epistemic_gain == before.existence_nats);
        const auto bf = static_cast<std::size_t>(before.offer_parts.best);
        CHECK(before.face_gains[bf] > 0.0f);   // the controller's per-face view carries it too (it read [0,0,0,0] live)
        CHECK(before.promised_nats == shape_only.promised_nats);   // the promise/delivery log stays the shape's

        // one successful look: a mask of this class over the predicted silhouette, integrated as the silhouette channel does
        exist::SensorModel sm; sm.clutter_prob = kClutter;
        ex.integrate(exist::mask_evidence(400.0f, 0.0f, 400, sm), 1.0f);
        const float p1 = sigmoid(ex.logodds());
        const EpistemicProposal after = planner.compute(b, 0.0f, params().sigma_base_m, cam, {}, {}, std::nullopt, nullptr,
                                                        exist::ExistenceLook{p1, kClutter});
        EpistemicProposal held = before;                       // the engine path's offer cache holds `before`…
        rc::nbv::refresh_existence(held, exist::ExistenceLook{p1, kClutter});   // …and re-prices it on the current P(exists)
        std::printf("   after one detection: P(exists) %.3f, fresh gain %.4f, held+refreshed gain %.4f\n", p1, after.epistemic_gain,
                    held.epistemic_gain);
        CHECK(p1 > p0);
        CHECK(after.valid and after.epistemic_gain < before.epistemic_gain);
        CHECK(held.epistemic_gain < before.epistemic_gain);
        CHECK(held.face_gains[bf] < before.face_gains[bf]);
        // same belief, same P(exists) ⇒ re-pricing a held proposal equals planning afresh (the face did not move)
        CHECK(after.offer_parts.best == held.offer_parts.best and after.epistemic_gain == held.epistemic_gain);
    }

    // ── 3. two objects, different P(exists) and P(detect): different gains ─────────────────────────────────────
    {
        const auto room = std::vector<Eigen::Vector2f>{{-8.0f, -8.0f}, {8.0f, -8.0f}, {8.0f, 8.0f}, {-8.0f, 8.0f}};
        const std::vector<rc::nbv::Obstacle> none;
        rc::nbv::Target big;   big.w = 1.0f; big.h = 1.0f; big.z0 = 0.0f; big.z1 = 1.0f;
        rc::nbv::Target small; small.w = 0.30f; small.h = 0.30f; small.z0 = 0.0f; small.z1 = 0.45f; small.cx = 3.0f;
        rc::nbv::CountableInputs in{cam, 0.3f, none, room};
        const auto zero = [](int, float) { return 0.0f; };
        const auto no_bid = [](float) { return 0.0f; };
        in.existence = exist::ExistenceLook{0.6f, kClutter};
        const auto a = rc::nbv::plan_countable(big, in, zero, no_bid);
        in.existence = exist::ExistenceLook{0.35f, kClutter};
        const auto c = rc::nbv::plan_countable(small, in, zero, no_bid);
        const float pda = a.plan.face_p_detect[static_cast<std::size_t>(a.plan.best_face)];
        const float pdc = c.plan.face_p_detect[static_cast<std::size_t>(c.plan.best_face)];
        std::printf("3. object A: P(exists) .60, P(detect) %.4f, gain %.4f | object B: P(exists) .35, P(detect) %.4f, gain %.4f\n",
                    pda, a.proposal.epistemic_gain, pdc, c.proposal.epistemic_gain);
        CHECK(a.proposal.valid and c.proposal.valid);
        CHECK(pda != pdc);
        CHECK(a.proposal.epistemic_gain != c.proposal.epistemic_gain);
        CHECK(a.proposal.epistemic_gain > 0.0f and c.proposal.epistemic_gain > 0.0f);

        // ── 4. no existence ⇒ the plan is the one without the term, bit for bit ──
        rc::nbv::CountableInputs bare{cam, 0.3f, none, room};
        const auto kConst = [](int face, float) { return 0.5f + 0.1f * face; };
        const auto one = [](float) { return 1.0f; };
        const auto r0 = rc::nbv::plan_countable(big, bare, kConst, one);
        CHECK(r0.existence_nats == 0.0f);
        for (std::size_t i = 0; i < 4; ++i)
            CHECK(std::bit_cast<std::uint32_t>(r0.plan.face_gains[i]) == std::bit_cast<std::uint32_t>(r0.plan.face_base_gains[i]));
        const auto b0 = static_cast<std::size_t>(r0.plan.best_face);
        CHECK(r0.proposal.epistemic_gain == r0.plan.face_p_detect[b0] * kConst(r0.plan.best_face, 0.0f));
        // and with it, the shape part is unchanged and the existence part ADDS (no max with anything)
        bare.existence = exist::ExistenceLook{0.5f, kClutter};
        const auto r1 = rc::nbv::plan_countable(big, bare, kConst, one);
        std::printf("4. bare gain %.4f (face %d) | + existence: gain %.4f (face %d, I %.4f)\n", r0.proposal.epistemic_gain,
                    r0.plan.best_face, r1.proposal.epistemic_gain, r1.plan.best_face, r1.existence_nats);
        const auto b1 = static_cast<std::size_t>(r1.plan.best_face);
        CHECK(r1.existence_nats > 0.0f);
        CHECK(r1.proposal.epistemic_gain == r1.plan.face_p_detect[b1] * kConst(r1.plan.best_face, 0.0f) + r1.existence_nats);
    }

    std::printf(bad ? "existence_look_info_test: FAILED\n" : "existence_look_info_test: OK\n");
    return bad ? 1 : 0;
}
