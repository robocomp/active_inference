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
    double prev = -std::numeric_limits<double>::infinity();
    bool flat = true;
    for (const int n : {1, 2, 4, 6})
    {
        const PlaceBelief b = place(0.2, n);
        const double old_form = saturated_vision(b.Sc(), b.lambda());
        std::println("    {} views: Sc {:+8.2f} Sk {:+8.2f}  vision {:+.2f}  (old form {:+.2f})", n, b.Sc(), b.Sk(), b.L_evidence(), old_form);
        flat = flat and b.L_evidence() < old_form;
        if (n > 1) flat = flat and b.L_evidence() <= prev + 0.05;
        prev = b.L_evidence();
    }
    check(flat, "a look-alike's views are worth less than the old form gave them, and more views do not raise them");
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
        const double d = view_bern_llr(40, 0.5, fbar(0.5), 16.0);
        check(std::abs(L.perceptual_sum() - float(d)) < 1e-3f, std::format("the ZED view term is view_bern_llr's ({:+.3f})", d));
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

    std::println("{}", failures == 0 ? "ALL PASS" : std::format("{} FAILED", failures));
    return failures == 0 ? 0 : 1;
}
