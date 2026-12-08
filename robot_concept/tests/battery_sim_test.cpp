// Offline test of the simulated battery (src/battery_sim.h, src/battery_source.h). No DSR, no Qt.
//   make -C build battery_sim_test && bin/battery_sim_test
#include "battery_sim.h"
#include "battery_source.h"
#include <clocale>
#include <cmath>
#include <cstdio>
#include <tuple>

using namespace rc::battery;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
static bool near(double a, double b, double tol) { return std::abs(a - b) <= tol; }

static SimTruth truth()
{
    SimTruth t;
    t.capacity_wh = 200; t.initial_soc = 0.5; t.p_idle_w = 40; t.k_v_w_per_mps = 60;
    t.k_w_w_per_radps = 25; t.p_core_w = 4; t.charge_power_w = 150; t.v_empty = 21; t.v_full = 25.2;
    return t;
}

// Run `seconds` at `hz` with constant inputs.
static BatterySim run(const SimTruth& t, const Inputs& in, double seconds, double hz)
{
    BatterySim b(t);
    const int n = static_cast<int>(std::lround(seconds * hz));
    for (int i = 0; i < n; ++i)
        b.step(1.0 / hz, in);
    return b;
}

static void test_idle_one_hour()
{
    const auto b = run(truth(), {}, 3600, 10);
    CHECK(near(b.energy_wh(), 100.0 - 40.0, 1e-6));          // 40 W for 1 h = 40 Wh
    const auto r = b.reading();
    CHECK(near(r.drain_w, 40.0, 1e-4));
    CHECK(near(r.ttg_s, 60.0 * 3600 / 40.0, 1.0));            // 60 Wh at 40 W = 1.5 h
    CHECK(not r.charging and r.current_a > 0.f);
}

static void test_motion_and_load_add()
{
    Inputs in; in.v_mps = -0.5; in.w_radps = 0.4; in.busy_cores = 3;   // signs ignored
    const auto b = run(truth(), in, 3600, 10);
    CHECK(near(100.0 - b.energy_wh(), 40 + 30 + 10 + 12, 1e-6));   // 92 Wh
}

static void test_charging_on_pad()
{
    Inputs in; in.on_pad = true;
    const auto b = run(truth(), in, 600, 10);                 // 10 min at net +110 W
    CHECK(near(b.energy_wh(), 100.0 + 110.0 / 6.0, 1e-6));
    const auto r = b.reading();
    CHECK(r.charging and r.current_a < 0.f);
}

static void test_full_stays_full_empty_stays_empty()
{
    auto t = truth();
    t.initial_soc = 1.0;
    Inputs dock; dock.on_pad = true;
    CHECK(near(run(t, dock, 3600, 10).soc(), 1.0, 1e-12));
    t.initial_soc = 0.0;
    CHECK(near(run(t, {}, 3600, 10).soc(), 0.0, 1e-12));
    t.initial_soc = 0.01;                                     // 2 Wh, drained in 3 min, then 0
    CHECK(near(run(t, {}, 3600, 10).soc(), 0.0, 1e-12));
}

static void test_dt_invariance()
{
    Inputs in; in.v_mps = 0.3; in.w_radps = 0.2; in.busy_cores = 2.5;
    const auto a = run(truth(), in, 1800, 10), b = run(truth(), in, 1800, 50);
    CHECK(near(a.energy_wh(), b.energy_wh(), 1e-6));
    // also across the empty clamp
    auto t = truth(); t.initial_soc = 0.05;
    CHECK(near(run(t, in, 1800, 10).energy_wh(), run(t, in, 1800, 50).energy_wh(), 1e-9));
}

// TTG divides by the AVERAGED drain: a load flipping every second (idle 40 W vs +20 cores = 120 W) must
// give a steady time to empty, at the mean 80 W, and the same at 10 Hz and 50 Hz.
static void test_ttg_uses_average_drain()
{
    const auto flip = [](double hz)
    {
        BatterySim b(truth(), 300.0);
        Inputs idle, busy; busy.busy_cores = 20;
        float lo = 1e9f, hi = -1e9f;
        const int n = static_cast<int>(3600 * hz);
        for (int i = 0; i < n; ++i)
        {
            b.step(1.0 / hz, (i / static_cast<int>(hz)) % 2 ? busy : idle);
            if (i > n * 5 / 6) { const auto a = static_cast<float>(b.avg_drain_w()); lo = std::min(lo, a); hi = std::max(hi, a); }
        }
        return std::tuple{b, lo, hi};
    };
    const auto [b10, lo, hi] = flip(10);
    const auto b50 = std::get<0>(flip(50));
    CHECK(near(b10.avg_drain_w(), 80.0, 0.5));                 // mean of 40 and 120
    CHECK((hi - lo) / hi < 0.01);                              // drain TTG divides by: < 1 % ripple (raw is ±50 %)
    CHECK(near(b10.reading().ttg_s, b10.energy_wh() * 3600.0 / b10.avg_drain_w(), 1.0));
    CHECK(near(b10.avg_drain_w(), b50.avg_drain_w(), 1e-6));   // sample-rate independent
    CHECK(near(b10.reading().drain_w, 120.0, 1e-4) or near(b10.reading().drain_w, 40.0, 1e-4));   // battery_P raw
}

static void test_pad_geometry()
{
    Pad p; p.x = 1; p.y = 2; p.yaw = 0.5; p.size_x = 0.6; p.size_y = 0.4;
    CHECK(on_pad(p, 1, 2));
    CHECK(on_pad(p, 1 + 0.29 * std::cos(0.5), 2 + 0.29 * std::sin(0.5)));      // along the long side
    CHECK(not on_pad(p, 1 - 0.21 * std::sin(0.5), 2 + 0.21 * std::cos(0.5))); // past the short half-side
}

static void test_source_uses_stamps_not_calls()
{
    Pad pad; pad.x = 100;   // far away
    SimBatterySource s(truth(), pad);
    CHECK(not s.read().has_value());
    MotionSample m; m.stamp_ms = 1000; m.has_gt = true;
    s.observe_motion(m);
    m.stamp_ms = 1000 + 3600 * 1000; s.observe_motion(m);    // one hour in ONE call
    m.stamp_ms = 1000 + 3600 * 1000; s.observe_motion(m);    // repeated stamp: no time
    m.stamp_ms = 500;                s.observe_motion(m);    // out of order: no time
    const auto r = s.read();
    CHECK(r.has_value() and near(r->soc, 0.3, 1e-5));        // 100 - 40 = 60 Wh of 200
    // onto the pad: charging
    m.gt_x = 100; m.stamp_ms = 1000 + 3600 * 1000 + 1;   s.observe_motion(m);
    m.stamp_ms += 600 * 1000;                             s.observe_motion(m);
    CHECK(s.read()->charging and s.read()->soc > 0.3f);
}

static void test_proc_stat()
{
    const auto a = parse_proc_stat("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4\n");
    CHECK(a.has_value() and a->total == 1000 and a->busy == 150);
    const auto b = parse_proc_stat("cpu  300 0 150 1400 150 0 0 0 0 0\n");
    CHECK(b.has_value() and near(busy_cores(*a, *b, 16), 16.0 * 300 / 1000, 1e-12));
    CHECK(not parse_proc_stat("intr 1 2 3").has_value());
    CHECK(near(busy_cores(*b, *a, 16), 0.0, 0.0));            // counter going back = no reading
}

static void test_real_stub()
{
    RealBatterySource r;
    CHECK(not r.read().has_value());
}

int main()
{
    std::setlocale(LC_ALL, "");   // agents run under es_ES: the parser must not care
    test_idle_one_hour();
    test_motion_and_load_add();
    test_charging_on_pad();
    test_full_stays_full_empty_stays_empty();
    test_dt_invariance();
    test_ttg_uses_average_drain();
    test_pad_geometry();
    test_source_uses_stamps_not_calls();
    test_proc_stat();
    test_real_stub();
    std::printf(fails ? "battery_sim_test: %d FAILED\n" : "battery_sim_test: all passed\n", fails);
    return fails ? 1 : 0;
}
