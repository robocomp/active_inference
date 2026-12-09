// test_door_geo_view_bound.cpp — DR2: ONE VIEW OF THE GEOMETRY CHANNEL CANNOT CARRY MORE THAN ONE VIEW'S INFORMATION.
//
// ★WHAT THE LIVE RUNS SHOWED (dr1acc_01/02/04, leg 3, 2026-12-08). door_2 (DOOR_1's face in room_2), restored at L 7.7 from the
//  store1 fixture, died in ONE cycle: door_existence_log geo_dl −150.3 (01, cycle 1256, view 4), −164.9 (02), −159.9 (04). Its
//  remembered ledger (fixture ltsm_20261208_024030_478, r2_door_2) holds view 4 as a LEGACY geometry aggregate: 13 frames, weighted
//  mean x̄ = 6.81, and the LAST frame's controls mu0 0.879, mu1 0.916, s² 0.000343 (s = 0.0185: two or three control contours that
//  happened to agree). The legacy view term re-prices the whole view's mean with the last frame's controls as if s were known:
//  w̄ (x̄ − mu0)² − (x̄ − mu1)²) / 2s² = +168.9 nats. One live frame joined the view with its own controls (s 0.154) and re-priced
//  it to +18.6: Δ = −150.3, reproduced to 0.1 nat for any x and weight of that frame (the fit, DR1's I-2 field included, cannot
//  matter). The restore's carried_sc had absorbed the +169 to keep L = 7.7, so the ledger's drop went straight into L.
//
// ★THE MODEL. s is ESTIMATED from the frame's k ≥ 2 control contours, so a frame's statistic is predicted by a Student-t of k − 1
//  degrees of freedom, not a Gaussian of known s (ViewLedger::add_geometry_t, the one-model form). Its log ratio
//  l(z) = −(ν+1)/2 [ln(1 + (z − δ)²/ν) − ln(1 + z²/ν)], δ = mu1_sd, is BOUNDED in z: B(ν, δ) = sup_z |l|. A view's term is the
//  weighted mean of its frames' terms (w ≤ 1), so it lies in [−B, B] for the largest ν among its frames. A remembered legacy
//  aggregate keeps neither its frames nor their k: it is re-read under the least-informative frame consistent with it (k = 2,
//  ν = 1) at its mean.
//
// Bands (stated before the run; B computed here by brute force over z, independently of the code):
//   (1) the fixture's view-4 aggregate, parsed flag-off (GeometryMayRefute false: one-sided): 0 <= its geometry term <= B(1, δ̂),
//       δ̂ = (mu1 − mu0)/s = 2.0 (the mu1_sd it was written under). Today: +168.9.
//   (2) one live frame (x 0.854, mu0 0.810, s 0.154, mu1_sd 2, w 1, k = 2 and k = 6) joins that view: |Δ view term| <= max(B(1,2), B(k−1,2))
//       (old and new terms both lie in [0, that]). Today: −150.3.
//   (3) the whole r2_door_2 ledger restored with its remembered L (7.720745, physical 2.016962) — truth: DOOR_1 exists, prior 0.4,
//       so truth is not the prior — then 60 frames on view 4 at the ABSENT mean (x = mu0, the adversarial case) or the PRESENT mean
//       (x = mu0 + 2s): L_evidence falls by at most max(B(1,2), B(5,2)) (one view's information), and P(exists) stays >= 0.6 under
//       the D01 base −0.41.
//   (4) a flag-off ledger holding framed geometry serialises and parses back flag-off with the same terms (not an empty ledger).
#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>
#include "../src/core/view_ledger.h"
#include "../src/core/place_belief.h"

using namespace rc::door::core;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static const char* kView4 = "VL3 1 -0.5095405 1.6306022 4 0 169.166 20 1.5809187922895822 0.5022996828192845 0.03513152925261432 3.8066626 "
    "1 0.11763019859790802 0.0012755854986608028 0.011763020418584347 2.3025851 13 23.42478011310226 3.4391128569841385 0.8794023 0.9164421 "
    "0.00034298724 13 0.012372262173410548 1.9523193780332804 1 4 0.002 12 1 0.8 11.105797708034515";
static const char* kView4NoGeo = "VL3 1 -0.5095405 1.6306022 4 0 169.166 20 1.5809187922895822 0.5022996828192845 0.03513152925261432 3.8066626 "
    "1 0.11763019859790802 0.0012755854986608028 0.011763020418584347 2.3025851 0 0 0 0.8794023 0.9164421 "
    "0.00034298724 13 0.012372262173410548 1.9523193780332804 1 4 0.002 12 1 0.8 11.105797708034515";
static const char* kDoor2 = "VL3 11 -0.19508006 1.1321633 2 0 0.8639094 167 12.125059587681218 13.908248543011723 0.26944577018359916 3.8066626 5 0.3176034800708294 0.003197161393472925 0.03176034917123616 2.3025851 139 83.54849971453085 19.025362281128764 1.1022108 3.3393176 1.2511618 128 5.688729890807675 20.28241085447371 1 4 0.002 12 1 0.8 105.45354741811752 -0.64313084 2.5397806 2 0 27.325829 57 3.3962888044731754 6.643009255698416 0.0754730846932567 3.8066626 31 0.4763899657991715 2.6008976289303973 0.047638997461035615 2.3025851 59 53.34323021316584 6.774745284906005 0.4158655 0.5467598 0.0042833285 59 5.321811061432408 43.326463885605335 1 4 0.002 12 1 0.8 50.370407462120056 -0.47496265 3.7557724 2 0 3.0892138 89 11.842657398665324 43.87543699442176 0.26317016507528024 3.8066626 35 0.11678776479675435 3.562605512110167 0.011678776561893756 2.3025851 89 286.9312908798009 25.550108551979065 7.9585366 36.01423 196.78046 94 7.570809990867055 82.03406202793121 1 4 0.002 12 1 0.8 80.81272637844086 -1.0292779 2.6261573 4 0 0.9543131 167 34.33472251020456 31.887330939702224 0.7629938339758477 3.8066626 4 0.1960264928638935 0.009755573060829192 0.01960264937952161 2.3025851 168 236.65366747239705 60.75822845663255 2.8760538 10.399667 14.151189 99 0.9102323819247964 30.319098763167858 1 4 0.002 12 1 0.8 83.45936912298203 -0.5095405 1.6306022 4 0 169.166 20 1.5809187922895822 0.5022996828192845 0.03513152925261432 3.8066626 1 0.11763019859790802 0.0012755854986608028 0.011763020418584347 2.3025851 13 23.42478011310226 3.4391128569841385 0.8794023 0.9164421 0.00034298724 13 0.012372262173410548 1.9523193780332804 1 4 0.002 12 1 0.8 11.105797708034515 0.5966367 1.1756917 4 0 0.926393 120 0.7133207506605361 1.5213168093541753 0.015851572060133517 3.8066626 1 0.1927420049905777 0.0015557176666334271 0.01927420124411583 2.3025851 77 46.03118664194045 13.742361019231346 0.91462755 2.4057646 0.5558724 20 0.3216936995520913 1.6430251840502024 1 4 0.002 12 1 0.8 18.170334577560425 1.0538186 2.1551409 4 0 18.282871 42 9.85792406462133 9.018954872037284 0.21906498103635386 3.8066626 9 0.1738114394247532 0.3348802425316535 0.0173811444437888 2.3025851 43 303.3063915105653 31.98533868789673 2.5969825 3.7275677 0.31955582 38 0.6159643452452029 25.183787874877453 1 4 0.002 12 1 0.8 34.29756462574005 0.8354118 3.3912323 4 0 2.29175 173 15.066696033962817 52.07479151093867 0.3348154695768304 3.8066626 81 0.42146525773569965 1.9485515775741078 0.042146526403486 2.3025851 172 370.9227184103352 53.56238506293479 4.7912354 10.894286 9.311807 182 10.247644816410176 157.54555199295282 1 4 0.002 12 1 0.8 165.85811918973923 0.6900818 4.638333 4 0 8.099323 49 3.4509868937857444 12.033106411225162 0.07668859736432349 3.8066626 23 0.043846553773624744 0.4598003791033989 0.0043846554253837945 2.3025851 47 129.1538954165545 13.400567989366621 1.5045699 2.890991 0.48054084 57 4.982757146363616 49.11516493558884 1 4 0.002 12 1 0.8 52.283137142658234 -0.62992775 0.17339996 4 0 -1.0728842e-06 4 4.2092237999704295e-06 0 9.353830752735757e-08 3.8066626 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1 4 0.002 12 1 0.8 0 -2.5452824 0.12758453 4 0 0 4 3.105633957020525e-16 0 6.901408701452037e-18 3.8066626 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1 4 0.002 12 1 0.8 0";

// B(nu, delta) = sup_z |l(z)|, brute force (the code is not consulted)
static double bound(double nu, double delta)
{
    double b = 0.0;
    for (double z = -200.0; z <= 200.0; z += 1e-3)
    {
        const double z1 = z - delta;
        b = std::max(b, std::fabs(-0.5 * (nu + 1.0) * (std::log1p(z1 * z1 / nu) - std::log1p(z * z / nu))));
    }
    return b;
}

int main()
{
    std::setlocale(LC_ALL, "");
    constexpr bool kMayRefute = false;   // Existence.GeometryMayRefute (default false), the live config
    const double B1 = bound(1.0, 2.0), B5 = bound(5.0, 2.0);
    std::printf("B(1,2) = %.3f   B(5,2) = %.3f\n", B1, B5);

    // (1)
    const auto L4 = ViewLedger::parse(kView4, kMayRefute);
    const auto L4n = ViewLedger::parse(kView4NoGeo, kMayRefute);
    CHECK(L4.has_value() and L4n.has_value() and L4->views().size() == 1);
    if (not L4 or not L4n) return 1;
    const double geo0 = L4->views()[0].llr - L4n->views()[0].llr;
    std::printf("(1) restored view-4 geometry term %.3f (band [0, %.3f])\n", geo0, B1);
    CHECK(geo0 >= -1e-5 and geo0 <= B1 + 1e-5);

    // (2)
    for (const int k : {2, 6})
    {
        ViewLedger L = *L4;
        const float before = L.views()[0].llr;
        L.add_geometry_t(0, 0.854246f, 1.0f, 0.810179f, 0.154459f * 0.154459f, 2.0f, k, kMayRefute);
        const float d = L.recompute(0, kMayRefute);
        const double lim = std::max(B1, bound(k - 1.0, 2.0));
        std::printf("(2) k %d: one live frame moves view 4 by %+.3f (band ±%.3f); view llr %.3f -> %.3f\n", k, d, lim, before, L.views()[0].llr);
        CHECK(std::fabs(d) <= lim + 1e-4);
    }

    // (3)
    for (const bool present : {false, true})
    {
        const auto Lp = ViewLedger::parse(kDoor2, kMayRefute);
        CHECK(Lp.has_value());
        if (not Lp) return 1;
        PlaceBelief b;
        b.ledger = *Lp;
        b.remember(7.720745f, 2.016962f);
        const float L0 = b.L_evidence();
        const float s = 0.154459f, mu0 = 0.810179f;
        std::size_t v4 = 4;
        for (int i = 0; i < 60; ++i)
        {
            b.ledger.add_geometry_t(v4, present ? mu0 + 2.0f * s : mu0, 1.0f, mu0, s * s, 2.0f, 6, kMayRefute);
            b.ledger.recompute(v4, kMayRefute);
        }
        const float L1 = b.L_evidence();
        const float P = 1.0f / (1.0f + std::exp(-(-0.41f + L1)));
        std::printf("(3) %s frames on view 4: L_ev %.3f -> %.3f (drop band %.3f), P(exists) %.3f\n", present ? "present" : "absent ",
                    L0, L1, std::max(B1, B5), P);
        CHECK(std::fabs(L0 - 7.720745f) < 1e-3f);
        CHECK(L0 - L1 <= std::max(B1, B5) + 1e-3);
        CHECK(P >= 0.6f);
    }

    // (4)
    {
        ViewLedger L = *L4;
        L.add_geometry_t(0, 0.9f, 0.7f, 0.81f, 0.02f, 2.0f, 4, kMayRefute);
        L.recompute(0, kMayRefute);
        const std::string s = L.serialise();
        const auto R = ViewLedger::parse(s, kMayRefute);
        std::printf("(4) flag-off framed ledger: '%.4s…' parses back with %zu view(s)\n", s.c_str(), R ? R->views().size() : 0);
        CHECK(R.has_value() and R->views().size() == 1 and std::fabs(R->views()[0].llr - L.views()[0].llr) < 1e-4f);
    }
    std::printf(fails == 0 ? "test_door_geo_view_bound: ALL PASS\n" : "test_door_geo_view_bound: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
