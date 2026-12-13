// test_door_view_rate.cpp — one shared detection rate per view, and a look-alike whose rate fraction persists over the place
// (view_ledger.h view_bern_llr / lookalike_sum, place_belief.h the look-alike-aware saturation).
//
// door_22 (tourY_p1, 2026-12-12): its ZED view 3 held 148 frames at q̄ 0.33 with 7 soft hits; scored as ONE trial at the mean frame
// its term was −0.18, the most a long stare could ever say. And the hits it did get, on a fridge at a fifth of a door's rate, were
// worth what a door's are. Checks:
//   (a) a door view at its predicted rate confirms; a long stare with no hits refutes much harder than the one-trial miss ln(1 − q̄);
//   (b) look-alike hits (a fifth of the door's rate, in every view) give a LOWER vision term than the old form, and it does not climb with
//       more views; a door's hits stay high;
//   (c) look-alikes do not get stronger: a perfect look-alike (hits at the door's rate) is held near the old bound ln(1/λ);
//   (d) remember() still reproduces L_evidence when Sk ≠ Sc;
//   (e) the ledger: the ZED view term is view_bern_llr's; serialise/parse keeps both sums.
// Built by tests/CMakeLists.txt (door_core_lib). Run from door_concept/.
#include <clocale>
#include <cmath>
#include <print>
#include <string>
#include <array>
#include <algorithm>
#include <numbers>
#include <vector>
#include "core/detector_llr.h"
#include "core/place_belief.h"
#include "core/view_ledger.h"
#include "core/place_table.h"

using namespace rc::door::core;

static int failures = 0;
static void check(bool ok, const std::string& what)
{
    std::println("  [{}] {}", ok ? "PASS" : "FAIL", what);
    if (not ok) ++failures;
}

int main()
{
    std::setlocale(LC_ALL, "");
    const DetectorModel zed = default_detectors().zed;
    const auto fbar = [&](double q) { return double(false_alarm_eff(zed, float(q))); };
    const double c = kViewHitScale;

    std::println("(a) one view");
    {
        const double d = view_bern_llr(100, 0.6, fbar(0.6), 100 * c * 0.6);
        std::println("    100 frames at the predicted rate: {:+.2f}", d);
        check(d > 0.0, "a view at the door's predicted rate confirms");
        const double d0 = view_bern_llr(150, 0.33, fbar(0.33), 0.0);
        const double one_trial = std::log((1.0 - 0.33) / (1.0 - fbar(0.33)));
        std::println("    150 frames at q 0.33, no hit: {:+.2f} (one trial at the mean frame: {:+.2f})", d0, one_trial);
        check(d0 < 3.0 * one_trial and std::isfinite(d0), "a long stare with no hits refutes much harder than one trial, and stays finite");
        check(view_bern_llr(50, 0.0, 0.0, 0.0) == 0.0, "a view the detector cannot report from says nothing");
        check(std::isfinite(view_bern_llr(24, 2e-4, fbar(2e-4), 0.01)) and std::abs(view_bern_llr(24, 2e-4, fbar(2e-4), 0.01)) < 3.0,
              "a near-zero q with a stray soft hit says little");
    }

    // a place seen from `views` viewpoints, 150 frames each at q 0.33, hits at `frac` of a door's rate
    const auto place = [&](double frac, int views)
    {
        PlaceBelief b;
        b.ledger.view_rate_model = true;
        for (int v = 0; v < views; ++v)
        {
            const auto i = b.ledger.observe({float(v) * 2.f - 6.f, 0.f}, {0.f, 3.f}, {0.f, -1.f}, 1.f, 0.f, 0);
            const double rate = frac * c * 0.33;
            for (int f = 0; f < 150; ++f)
                b.ledger.add_bernoulli(i, Channel::Zed, 0.33f, zed, std::floor((f + 1) * rate) > std::floor(f * rate) ? 1.0f : 0.0f);
            b.ledger.recompute(i, false);
        }
        return b;
    };
    std::println("(b) look-alike hits at a fifth of a door's rate; a door's hits");
    // Re-derived (owner 12-13): with the door's own rate scale s ~ LogNormal(0, σ_s) (kDoorRateScaleSigma) both D and K fit a fifth-rate
    // stream, and as views accumulate their Occam factors cancel; vision tends to −ln λ + ln p_D(y) − ln p_K(y) at y = ln 0.2 (rate_sums).
    // The first views can climb toward that (both posteriors still broad); what the model says is that past the transient the views do
    // not raise it, it converges to the limit, and it is below the old form throughout.
    // ln p_D(y) − ln p_K(y) at y = ln s0 (view_ledger.h rate_sums: D's v = s, K's v = u·s)
    const auto lnps = [](double s0)
    {
        const double sg = kDoorRateScaleSigma, y = std::log(s0);
        return -0.5 * (y / sg) * (y / sg) - std::log(sg * std::sqrt(2.0 * std::numbers::pi))
               - (y + 0.5 * sg * sg + std::log(0.5 * std::erfc((y + sg * sg) / (sg * std::numbers::sqrt2))));
    };
    bool flat = true;
    double v6 = 0, v25 = 0, lim = 0;
    for (const int n : {1, 2, 4, 6, 12, 25})
    {
        const PlaceBelief b = place(0.2, n);
        const double old_form = saturated_vision(b.Sc(), b.lambda());
        std::println("    {} views: Sc {:+8.2f} Sk {:+8.2f}  vision {:+.2f}  (old form {:+.2f})", n, b.Sc(), b.Sk(), b.L_evidence(), old_form);
        flat = flat and b.L_evidence() < old_form;
        if (n == 6) v6 = b.L_evidence();
        if (n == 25) v25 = b.L_evidence();
        lim = -std::log(b.lambda()) + lnps(0.2);
    }
    std::println("    limit −ln λ + ln p_D/p_K at 0.2 = {:+.2f}", lim);
    flat = flat and v25 <= v6 and std::abs(v25 - lim) < std::abs(v6 - lim);
    check(flat, "a look-alike's views are worth less than the old form gave them, and past the first views they fall toward the derived limit");
    const PlaceBelief door = place(1.0, 4);
    std::println("    door, 4 views: Sc {:+.2f} Sk {:+.2f} vision {:+.2f}", door.Sc(), door.Sk(), door.L_evidence());
    check(door.L_evidence() > 3.0, "a door seen at its rate keeps a high vision term");

    std::println("(c) look-alikes do not get stronger");
    {
        // A look-alike firing exactly like a door is K at u = 1: Sk falls short of Sc only by the Occam factor of the one fraction u, whose
        // posterior narrows as 1/sqrt(frames) (Laplace) — so its gain over the old bound ln(1/λ) grows as ½ ln(frames), never linearly.
        const double cap = -std::log(door.lambda());
        const double g4 = place(1.0, 4).L_evidence() - cap, g25 = place(1.0, 25).L_evidence() - cap;
        std::println("    a perfect look-alike (hits at the door's rate): vision − ln(1/λ) = {:+.2f} at 4 views, {:+.2f} at 25 (Laplace: + {:.2f})",
                     g4, g25, 0.5 * std::log(25.0 / 4.0));
        check(g25 - g4 < std::log(25.0 / 4.0), "a look-alike firing exactly like a door gains only logarithmically over the old bound");
    }

    std::println("(d) remember()");
    {
        PlaceBelief r = place(0.2, 2);
        r.remember(1.5f, 0.0f);
        check(std::abs(r.L_evidence() - 1.5f) < 1e-3f, std::format("remember() reproduces L_evidence with Sk ≠ Sc ({:+.4f})", r.L_evidence()));
        PlaceBelief r2 = place(1.0, 2);
        r2.remember(-2.0f, 0.0f);
        check(std::abs(r2.L_evidence() + 2.0f) < 1e-3f, std::format("...and for a door-like ledger ({:+.4f})", r2.L_evidence()));
    }

    std::println("(e) the ledger");
    {
        ViewLedger L;
        L.view_rate_model = true;
        const auto i = L.observe({0.f, 0.f}, {0.f, 3.f}, {0.f, -1.f}, 1.f, 0.f, 0);
        for (int f = 0; f < 40; ++f) L.add_bernoulli(i, Channel::Zed, 0.5f, zed, f % 2 ? 0.8f : 0.0f);
        L.recompute(i, false);
        // the ZED view enters through the place's rate-scale integral: ln ∫ exp(view_bern_llr(…, s)) LogNormal(s; 0, σ_s) ds (independent
        // quadrature here: 4001-point trapezoid in ln s over ±8 σ)
        double mx = -1e300; std::vector<double> t;
        for (int j = 0; j <= 4000; ++j)
        {
            const double z = -8.0 + 16.0 * j / 4000.0;
            t.push_back(-0.5 * z * z + view_bern_llr(40, 0.5, fbar(0.5), 16.0, std::exp(kDoorRateScaleSigma * z)) + (j == 0 or j == 4000 ? std::log(0.5) : 0.0));
            mx = std::max(mx, t.back());
        }
        double acc = 0; for (const double x : t) acc += std::exp(x - mx);
        const double e = mx + std::log(acc * (16.0 / 4000.0) / std::sqrt(2.0 * std::numbers::pi));
        // ...as the ledger forms it (rate_sums, fix 2): per node the D marginal with both blind atoms, ln[π_b e^n + (1 − π_b)(π0 e^n + (1 − π0) e^d)],
        // and N's marginal n (its door-like reporter at the same multiplier); the place term is the RATIO of their s-integrals
        const auto trap = [&](auto&& f)
        {
            double m = -1e300; std::vector<double> tt;
            for (int j = 0; j <= 4000; ++j) { const double z = -8.0 + 16.0 * j / 4000.0; tt.push_back(-0.5 * z * z + f(std::exp(kDoorRateScaleSigma * z)) + (j == 0 or j == 4000 ? std::log(0.5) : 0.0)); m = std::max(m, tt.back()); }
            double a = 0; for (const double x : tt) a += std::exp(x - m);
            return m + std::log(a);
        };
        const double zd = trap([&](double v) { const ViewLL ll = view_bern_ll(40, 0.5, fbar(0.5), 16.0, v);
                                                const double dv = std::log(kViewBlindProb * std::exp(ll.n) + (1.0 - kViewBlindProb) * std::exp(ll.d));
                                                return std::log(kCameraBlindProb * std::exp(ll.n) + (1.0 - kCameraBlindProb) * std::exp(dv)); });
        const double zn = trap([&](double v) { return view_bern_ll(40, 0.5, fbar(0.5), 16.0, v).n; });
        const double d = zd - zn;
        std::println("    without the blind atom {:+.3f}, with it {:+.3f}", e, d);
        check(std::abs(L.perceptual_sum() - float(d)) < 2e-3f, std::format("the ZED view term is the rate-scale integral of view_bern_llr ({:+.3f} vs {:+.3f})", L.perceptual_sum(), d));
        auto P = ViewLedger::parse(L.serialise(), false);
        if (P) { P->view_rate_model = true; for (std::size_t v = 0; v < P->views().size(); ++v) P->recompute(v, false); }
        check(P.has_value() and std::abs(P->perceptual_sum() - L.perceptual_sum()) < 1e-3f
              and std::abs(P->lookalike_sum() - L.lookalike_sum()) < 1e-3, "serialise / parse keeps both sums");
    }

    std::println("(g) restore with the flag on (review C1)");
    {
        // a remembered door: 4 views x 150 frames under the view-rate model, written as a memory row, read back, restored, then the first
        // update (observe_place's first act is ledger.configure with this run's flags; no view is touched by a frame that sees nothing)
        const PlaceBelief seen = place(1.0, 4);
        PlaceRow row;
        row.L_evidence = 4.0f;
        row.physical = 0.0f;
        row.last_seen_wall_ms = 1000;
        row.sighted_wall_ms = 1000;
        const auto parsed = ViewLedger::parse(seen.ledger.serialise(), false);
        check(parsed.has_value(), "the remembered ledger parses");
        if (parsed) row.ledger = *parsed;
        const PlaceTable table(false, kLookalikeProbDefault, false, 0.f, /*view_rate_model=*/true);
        PlaceBelief b = table.restored_belief(row, 1000);
        const float at_restore = b.L_evidence();
        b.ledger.configure(false, false, true, false);   // the first frame
        const float first_frame = b.L_evidence();
        std::println("    remembered +4.00 -> restored {:+.4f} -> after the first frame {:+.4f}", at_restore, first_frame);
        check(std::abs(at_restore - 4.0f) < 1e-3f and std::abs(first_frame - 4.0f) < 1e-3f, "L is preserved through serialise, parse, remember and the first frame");
    }

    std::println("(h) a view the detector is blind in (review C3: absence was unbounded, -kappa m ln n per zero-hit view)");
    {
        // A door's view is, with probability pi_0, one the detector does not report it from at all (lighting, angle, an open leaf it was not
        // trained on): that view's frames are then false alarms only, as under N. So no stare, however long, says more than ln(pi_0).
        const double floor = std::log(kViewBlindProb);
        double prev = 0.0;
        bool bounded = true, falling = true;
        for (const double n : {30.0, 150.0, 2000.0, 20000.0})
        {
            const double d0 = view_bern_llr(n, 0.33, fbar(0.33), 0.0);
            std::println("    {:6.0f} frames at q 0.33, no hit: {:+.3f} (floor ln pi_0 = {:+.3f})", n, d0, floor);
            bounded = bounded and std::isfinite(d0) and d0 >= floor;
            falling = falling and d0 < prev;
            prev = d0;
        }
        check(bounded and falling, "a zero-hit view's term falls with its length but never below ln(pi_0) (and never turns positive)");
        // review C2: against INDEPENDENT false alarms a view's hits were an n-frame product (+100..+900 nats per view) while every other
        // channel is one trial per view. The false alarms of one view share one rate too (the same detector, the same viewpoint): N's view
        // marginal is a Beta-binomial at f with the same concentration, so a view at the door's rate grows like ln n, not like n.
        const double h150 = view_bern_llr(150, 0.33, fbar(0.33), 150 * c * 0.33), h1500 = view_bern_llr(1500, 0.33, fbar(0.33), 1500 * c * 0.33);
        std::println("    hits at the door's rate: 150 frames {:+.2f}, 1500 frames {:+.2f}", h150, h1500);
        check(h150 > 0.0 and h1500 > h150 and h1500 < 2.0 * h150, "a view's hits confirm, and ten times the frames is not ten times the evidence");
        // the atom costs a seen door almost nothing: a view at the door's rate loses at most -ln(1 - pi_0)
        const double hit = view_bern_llr(100, 0.6, fbar(0.6), 100 * c * 0.6);
        std::println("    100 frames at the predicted rate: {:+.3f}", hit);
        check(hit > 0.0, "a view at the door's predicted rate still confirms");
    }

    std::println("(i) one view is worth at most what the detector model says a report is worth (owner 12-13, #4 / review C2)");
    {
        // detector_llr.h: false_alarm is P(report | no door) PER VIEW at full visibility, passed through the door's front end (f_eff = fa q / hr).
        // So an empty place hosts a PERSISTENT reporter in a given view with rho = f / q = fa / hr, reporting as a door would; otherwise only
        // stray frames. N's view marginal is that mixture, and a view whose frames all report is worth at most -ln rho = ln(hr / fa): the
        // legacy hit constant, now DERIVED instead of imposed. More frames cannot buy more (the +9.5 per view that outvoted support at 593).
        const double cap = std::log(double(zed.hit_rate) / double(zed.false_alarm));
        bool capped = true;
        for (const double n : {8.0, 30.0, 150.0, 1500.0})
            for (const double q : {0.17, 0.33, 0.6})
            {
                const double all = view_bern_llr(n, q, fbar(q), n);
                std::println("    {:5.0f} frames at q {:.2f}, every frame a hit: {:+.3f} (cap ln(hr/fa) = {:+.3f})", n, q, all, cap);
                capped = capped and all <= cap + 1e-9 and all > 0.0;
            }
        check(capped, "a view whose every frame reports is worth at most ln(hit_rate / false_alarm) and more than nothing");
        // a single stray hit in a long stare is the stray-frame component's, not a door's
        check(view_bern_llr(150, 0.6, fbar(0.6), 1.0) < 0.0, "one hit in 150 frames at q 0.6 is evidence AGAINST a door");
    }

    std::println("(j) the door's own rate scale (owner 12-13, #5): a door reported at half its modelled rate is not a look-alike");
    {
        // D's rate is c q-bar times ONE unknown scale s per place, s ~ LogNormal(0, sigma_s); K's is u s, u in (0, 1] uniform. As views accumulate
        // both posteriors concentrate at the observed fraction and their Occam factors cancel, so vision tends to
        //     -ln(lambda) + ln( p_D(y0) / p_K(y0) ),  y0 = ln s0      (view_ledger.h rate_sums)
        // which for s0 = 1/2 is a positive constant: a door seen at half rate stays a door (it fell to -19.9 at 25 views without the scale).
        const double s0 = 0.5, sg = kDoorRateScaleSigma, y0 = std::log(s0);
        const double lnr = -0.5 * (y0 / sg) * (y0 / sg) - std::log(sg * std::sqrt(2.0 * std::numbers::pi))
                           - (y0 + 0.5 * sg * sg + std::log(0.5 * std::erfc((y0 + sg * sg) / (sg * std::numbers::sqrt2))));
        double v4 = 0, v25 = 0, lam = 0;
        for (const int n : {1, 4, 8, 25})
        {
            const PlaceBelief b = place(s0, n);
            std::println("    {:2d} views at half rate: Sc {:+.2f} Sk {:+.2f} vision {:+.2f}", n, b.Sc(), b.Sk(), b.L_evidence());
            if (n == 4) v4 = b.L_evidence();
            if (n == 25) v25 = b.L_evidence();
            lam = b.lambda();
        }
        const double limit = -std::log(lam) + lnr;
        std::println("    limit -ln(lambda) + ln p_D/p_K at 1/2 = {:+.2f}", limit);
        check(v25 > 0.0 and std::abs(v25 - limit) < std::abs(v4 - limit) + 1e-9, "a half-rate door stays believed and its vision term converges toward the derived limit");
    }

    std::println("(k) door_22 replay (tourDLw_p2): born with ledger +3.47 after 4 views, then views with no hit");
    {
        // door_22's ZED views as logged: (n, q-bar, soft hits) = (30, 0.14, 0.35), (149, 0.18, 3.08) before and at birth; after birth the views
        // it got were (79, 0.028), (39, 0.052), (53, 0.068) with no hit: the replay uses (50, 0.05) per view. Its other channels at birth (Sc +3.47
        // logged, of which the ZED +0.87: support +0.67, leaf depth +0.54, ...) are carried as a constant +2.60 shared by D and K (carried_sc);
        // the ZED part is the new model's own. Nothing refutes the carried channels later. Prior: base rate ln(0.4/0.6), the rest 0; delete line -1.079 (logged).
        const float base = std::log(0.4f / 0.6f), line = -1.07898f;
        const double nz = 50, qz = 0.05;
        const std::array<std::array<double, 3>, 4> born{{{30, 0.14, 0.35}, {149, 0.18, 3.08}, {30, 0.14, 0.35}, {149, 0.18, 3.08}}};
        const auto replay = [&](bool real, int after, std::vector<float>* Ls)
        {
            PlaceBelief b;
            b.prior.base_rate = base;
            b.ledger.view_rate_model = true;
            int vi = 0;
            const auto view = [&](double n, double q, double k)
            {
                const auto i = b.ledger.observe({float(vi) * 2.f - 6.f, 0.f}, {0.f, 3.f}, {0.f, -1.f}, 1.f, 0.f, vi);
                ++vi;
                const double rate = k / n;
                for (int f = 0; f < int(n); ++f)
                    b.ledger.add_bernoulli(i, Channel::Zed, float(q), zed, float(std::floor((f + 1) * rate) - std::floor(f * rate)));
                b.ledger.recompute(i, false);
            };
            for (const auto& v : born) view(v[0], v[1], v[2]);
            b.carried_sc = 3.47f - 0.87f;   // the logged split at birth: every channel but the ZED (support +0.67, leaf depth +0.54, ...) = +2.60
            for (int j = 0; j < after; ++j)
            {
                view(nz, qz, real ? std::round(c * qz * nz) : 0.0);   // a real door: its normal rate c q-bar (2 hits in 50 frames)
                if (Ls) Ls->push_back(b.L());
            }
            return b;
        };
        const PlaceBelief at_birth = replay(false, 0, nullptr);
        std::println("    at birth: Sc {:+.3f} L {:+.3f}", at_birth.Sc(), at_birth.L());
        // ── what the model derives (owner 12-13: pi_b = 1/7; pin the floor, not a removal). After N hitless views:
        //    D: the ZED's place term is ln[pi_b + (1 - pi_b) E_s exp(H(s) + N l0(s))] -> ln pi_b (every l0(s) < 0, so the E_s term -> 0);
        //    K: the same atom over E_v, and K at u -> 0 explains silence only on a shrinking set of v, so it -> ln pi_b as well (more slowly).
        //    So Sc -> carried + ln pi_b, Sk - Sc -> 0, and with vision = -ln[(1 - lambda) e^{-Sc} + lambda e^{Sk - Sc}]:
        //        L_floor = base - ln[(1 - lambda) e^{-(carried + ln pi_b)} + lambda]
        //    Nothing in the replay refutes the carried +2.6 (support, leaf depth): the cameras' silence alone cannot remove the place. ──
        const double carried = at_birth.carried_sc, lam = at_birth.lambda();
        const double sc_floor = carried + std::log(kCameraBlindProb);
        const double L_floor = base - std::log((1.0 - lam) * std::exp(-sc_floor) + lam);
        std::println("    derived floor: carried {:+.3f} + ln pi_b {:+.3f} = Sc {:+.3f}; L_floor = {:+.3f} - ln[(1-lambda) e^-Sc + lambda] = {:+.3f} (delete line {:+.3f})",
                     carried, std::log(kCameraBlindProb), sc_floor, base, L_floor, line);
        std::vector<float> Lp, Lr;
        const PlaceBelief end = replay(false, 200, &Lp);
        replay(true, 72, &Lr);
        std::string sp, sr;
        for (std::size_t i = 0; i < Lp.size(); i += 20) sp += std::format(" {:+.3f}", Lp[i]);
        for (std::size_t i = 0; i < Lr.size(); i += 8) sr += std::format(" {:+.2f}", Lr[i]);
        std::println("    phantom L every 20th hitless view:{} ... {:+.3f} at 200 (Sc {:+.3f}, Sk {:+.3f})", sp, Lp.back(), end.Sc(), end.Sk());
        std::println("    a real door (2 hits / 50 frames per view), every 8th view:{}", sr);
        // the approach: Sc falls onto sc_floor; L lies below L_floor by K's remaining Sk - Sc >= 0 (K at u -> 0 explains silence, slowly)
        check(std::abs(end.Sc() - sc_floor) < 1e-3 and Lp.back() <= L_floor + 1e-3 and Lp.back() > line,
              "door_22 settles onto its derived floor: Sc -> carried + ln pi_b, L at or below L_floor (K's Sk >= Sc), above the delete line");
        check(std::ranges::all_of(Lr, [&](float x) { return x > L_floor + 1.0; }), "a real door seen at its normal rate stays at its own level, above the phantom's floor");
    }

    std::println("{}", failures == 0 ? "ALL PASS" : std::format("{} FAILED", failures));
    return failures == 0 ? 0 : 1;
}
