// step0_cap_repro_test — Fable plan step 0 (2026-12-20): SYNTHETIC reproductions of the two faults the sofa replays showed.
// Run: ./step0_cap_repro_test. It REPORTS (and exits non-zero while the faults are present: it is a reproduction, not a guard).
//  (1) The footprint unobserved-axis boost λ = depth_unobs_precision·(1 − two_sided) uses a HARD point count (fixed band δ), so the
//      data energy JUMPS when θ moves a point across ±δ: a µm step of cy changes E by O(λ·Δfrac·r²) — the GN's predicted decrease
//      never matches and the update ends capped. Replay evidence: --depth-unobs 0 cut caps b28 28→0 %, s16 20→0 %, s17 100→9 %.
//  (2) LookHistory saturates at N_eff = 1/r_inf: with the pooled ACF (r_inf 0.495) a stared object has ~2.02 independent looks for
//      life, after which every new capture — from ANY viewpoint — adds span 0, so the camera channel weight is 0 for ever.
#include <cmath>
#include <cstdio>
#include <vector>
#include "countable_belief.h"
#include "capture_clock/capture_clock.h"

static int faults = 0;

static rc::CountableFrame one_face_cut_view(float cx, float cy, float w, float h, float H)
{
    rc::CountableFrame f;
    // front face (−Y) points, x over the visible LEFT 60 % only (a border-cut mask), plus a strip on the top surface near the front
    for (int i = 0; i < 40; ++i)
        for (int k = 0; k < 15; ++k)
            f.points.emplace_back(cx - 0.5f * w + 0.6f * w * float(i) / 39.0f, cy - 0.5f * h, 0.05f + (H - 0.05f) * float(k) / 14.0f);
    for (int i = 0; i < 40; ++i)
        for (int k = 0; k < 6; ++k)
            f.points.emplace_back(cx - 0.5f * w + 0.6f * w * float(i) / 39.0f, cy - 0.5f * h + 0.8f * h * float(k) / 5.0f, H);
    f.R.assign(f.points.size(), 0.0004f);
    return f;
}

static void footprint_jump(float depth_unobs)
{
    using namespace rc;
    const float cx = 0.0f, cy = 2.0f, w = 1.95f, h = 0.92f, H = 0.80f;
    CountableBeliefParams p;
    p.depth_unobs_precision = depth_unobs;
    p.prior_footprint_m = 1.95f; p.prior_footprint_std = 0.35f;   // the sofa's class prior
    const CountableBeliefState s0{cx, cy, H, 1.20f, 0.60f, 0.0f};   // off the truth in size (a fragment's seed)
    CountableBelief b(s0, p);
    const CountableFrame f = one_face_cut_view(cx, cy, w, h, H);
    const double step = 1e-5;   // 10 µm
    double worst = 0.0, sum = 0.0; int n = 0;
    double Eprev = b.persistent_data_energy(s0, s0, s0, f);
    for (int i = 1; i <= 4000; ++i)   // sweep cy over 4 cm
    {
        CountableBeliefState s = s0; s.cy = float(double(s0.cy) + i * step);
        const double E = b.persistent_data_energy(s, s, s, f);
        const double d = std::abs(E - Eprev);
        worst = std::max(worst, d); sum += d; ++n; Eprev = E;
    }
    const double median_like = sum / n;
    std::printf("  depth_unobs=%-7.0f  |ΔE| per 10 µm step: max %.3f nats, mean %.4f nats, max/mean %.0f\n", depth_unobs, worst, median_like,
                worst / std::max(median_like, 1e-12));
    if (depth_unobs > 0.0f and worst > 50.0 * median_like) { std::printf("  FAULT(1) reproduced: the energy jumps (non-smooth in θ)\n"); ++faults; }
}

static void look_saturation()
{
    using namespace rc::capture;
    // the pooled ACF shape: r falls from 1 to r_inf = 0.495 over a few seconds (values as the manifest's pooled row; only r_inf matters)
    const LookAcf acf = LookAcf::from_bins({0.1, 0.5, 1.0, 2.0, 4.0}, {0.9, 0.75, 0.62, 0.53, 0.495}, {1, 1, 1, 1, 1}, 0.1);
    SceneTime st; st.set_hardware();
    LookHistory lh;
    std::uint64_t t = 1'000'000;
    double tot = 0.0; float last = -1.0f; long first_zero = -1;
    // the live sofa_12 timeline: a stare captured every ~0.7 s (the fitter's slow cycle), then captures every ~0.09 s (turn-away, then
    // NEW viewpoints). Fast captures are highly correlated with the recent ones, so N_eff DROPS below its running maximum, and the span
    // (nominal looks beyond the maximum reached) stays 0 until N_eff re-climbs past it — near the 1/r_inf asymptote, effectively never.
    for (long k = 0; k < 3000; ++k)
    {
        t += (k < 850) ? 700 : 90;
        const float sp = lh.add(t, st, acf);
        tot += sp; last = sp;
        if (k >= 850 and sp == 0.0f and first_zero < 0) first_zero = k;
    }
    std::printf("  pooled r_inf %.3f: N_eff after 3000 captures %.3f (sup 1/r_inf %.3f), nominal looks %.1f, last span %.4f, first zero span at capture %ld\n",
                acf.r_inf, lh.n_eff(), 1.0 / acf.r_inf, tot, last, first_zero);
    if (last == 0.0f and first_zero >= 0) { std::printf("  FAULT(2) reproduced: every new capture is worth 0 looks, whatever the viewpoint\n"); ++faults; }
}

int main()
{
    std::printf("step0 (1) footprint boost energy jump on a cut one-face view:\n");
    footprint_jump(20000.0f);   // the sofa's AI2DepthUnobsPrecision
    footprint_jump(0.0f);
    std::printf("step0 (2) look-history saturation:\n");
    look_saturation();
    std::printf("step0_cap_repro_test: %d fault(s) reproduced\n", faults);
    return faults;
}
