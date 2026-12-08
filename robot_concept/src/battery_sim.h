#pragma once
// ── THE SIMULATED BATTERY (Webots) ──────────────────────────────────────────────────────────────────
// Pure, header-only, no DSR, no Qt: the integrator, the charger pad and the /proc/stat load meter.
// Unit-tested by tests/battery_sim_test.cpp. Design: docs/superpowers/specs/2026-12-05-battery-homeostasis-design.md,
// parts 1 and 6. This file is ONLY the simulator; the belief over the drain (learned online), the energy
// price and the stranding risk are later tasks of that design and must NOT read SimTruth.
//
// ★ SimTruth IS THE SIMULATOR'S TRUTH. Its coefficients are what the later drain learner has to recover
//   from the published soc/power trace, so they are written in config ([Battery] sim_*) and NEVER
//   published to the graph. A consumer that read them would make the learning test self-fulfilling.
//
// The model, all in SI:
//   P_drain  = p_idle + k_v·|v| + k_w·|ω| + p_core·busy_cores            [W]
//   P_charge = charge_power   while the robot's centre is on the pad      [W]   (constant power, no taper)
//   dE/dt    = P_charge − P_drain,   E ∈ [0, capacity]                    [Wh]
// The inputs are held constant over a step (zero-order hold), so the net power is constant inside it,
// E moves linearly, and clamping to [0, capacity] at the end of the step is EXACT: the result does not
// depend on how finely the same interval is cut (dt invariance; tested at 10 Hz vs 50 Hz).
// The clamp is physics (a cell holds no more than its capacity and no less than nothing), not a
// threshold in anyone's model.
//
// No taper near full: a constant-power charge is the plainest model and has no knee to tune. A real
// pack's constant-voltage phase is not simulated; add it here (as an exact solution, to keep dt
// invariance) when a consumer needs it.
//
// Voltage: a linear open-circuit curve between v_empty and v_full, no internal resistance. Current is
// the net power over that voltage, positive while DISCHARGING (negative on the charger).

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>

namespace rc::battery
{

// Defaults = SHADOW's estimate (2026-12-08). Pack: 2 kWh lithium polymer (owner) on the 48 V SVD48V base,
// so 13S: 13·4.2 = 54.6 V full, 13·3.3 = 42.9 V empty, 48.1 V nominal → ≈ 41.6 Ah.
//   p_idle 150 W : on-board PC idle ≈ 90 W + Helios-32 ≈ 12 W + Bpearl ≈ 13 W + ZED ≈ 2 W + Ricoh ≈ 3 W
//                  + router/IMU ≈ 10 W = 130 W, through ~90 % DC-DC → ≈ 145 W, + motor drivers on standby.
//   p_core 5 W   : desktop CPU ≈ 170 W at all 32 logical CPUs busy vs ≈ 30 W idle → 140/32 ≈ 4.4 W per busy
//                  logical CPU (the unit /proc/stat counts), /0.9 DC-DC ≈ 5 W.
//   k_v 15 W/(m/s): rolling resistance Crr ≈ 0.02 (polyurethane drive wheels + casters, indoor floor) × 55 kg
//                  (Webots proto) × 9.81 = 10.8 N → 10.8 W at 1 m/s at the wheel; motor·gearbox·driver
//                  efficiency ≈ 0.7 → ≈ 15 J per metre driven.
//   k_w 8 W/(rad/s): turning in place each wheel rolls ω·b/2 = 0.259 m per rad (b = 0.518 m) → ≈ 4 W per rad/s
//                  rolling, about doubled by caster swivel and tyre scrub.
//   Acceleration is omitted: ½·m·v² = 27.5 J per start at 1 m/s, a fifth of a second of idle power.
//   charge 500 W : a 10 A charger at 54.6 V (≈ 0.25 C), full charge in ≈ 4 h.
// Consequence: compute and sensors dominate. At 0.5 m/s with 8 busy cores P ≈ 150 + 7.5 + 40 ≈ 200 W, so a
// full pack lasts ≈ 10 h; driving costs ~5 % of the total. NOT MODELLED: the GPU (retina inference on the
// robot's 4090 can draw 150–300 W) — /proc/stat cannot see it; add an nvidia-smi term when it matters.
struct SimTruth
{
    double capacity_wh     = 2000.0;  // pack energy (nameplate; soc 0 = this much drawn, no reserve)
    double initial_soc     = 1.0;     // state of charge at agent start, [0,1]
    double p_idle_w        = 150.0;   // electronics + sensors + PC idle, robot standing still
    double k_v_w_per_mps   = 15.0;    // extra watts per m/s of advance speed (= J per metre)
    double k_w_w_per_radps = 8.0;     // extra watts per rad/s of turn rate (= J per radian)
    double p_core_w        = 5.0;     // watts per busy logical CPU
    double charge_power_w  = 500.0;   // power delivered by the charger while docked
    double v_empty         = 42.9;    // open-circuit voltage at soc 0 (13S LiPo, 3.3 V/cell)
    double v_full          = 54.6;    // open-circuit voltage at soc 1 (4.2 V/cell)
};

// The robot's own motion and load over one interval, held constant across it.
struct Inputs
{
    double v_mps      = 0.0;    // advance speed (sign ignored)
    double w_radps    = 0.0;    // turn rate (sign ignored)
    double busy_cores = 0.0;    // machine cores busy, e.g. 3.2 of 16
    bool   on_pad     = false;  // robot centre on the charger's contact pad
};

// What any battery source reports (sim now, a real readout later).
struct Reading
{
    float soc       = 0.f;   // state of charge, [0,1]
    float voltage_v = 0.f;
    float current_a = 0.f;   // positive discharging, negative charging
    float drain_w   = 0.f;   // power drawn by the robot (not net of charging)
    float ttg_s     = -1.f;  // time to empty at the current drain; -1 = no drain (unknown)
    bool  charging  = false;
};

inline double drain_power_w(const SimTruth& t, const Inputs& in)
{
    return t.p_idle_w + t.k_v_w_per_mps * std::abs(in.v_mps) + t.k_w_w_per_radps * std::abs(in.w_radps)
         + t.p_core_w * std::max(0.0, in.busy_cores);
}

inline double charge_power_w(const SimTruth& t, const Inputs& in) { return in.on_pad ? t.charge_power_w : 0.0; }

class BatterySim
{
public:
    // ttg_tau_s: time constant of the drain average that time-to-empty divides by (see reading()).
    explicit BatterySim(const SimTruth& t, double ttg_tau_s = 300.0)
        : t_(t), e_wh_(std::clamp(t.initial_soc, 0.0, 1.0) * t.capacity_wh), tau_s_(ttg_tau_s) {}

    // Advance by dt seconds with the inputs held constant. dt <= 0 is a no-op (a repeated or
    // out-of-order stamp, not elapsed time).
    void step(double dt_s, const Inputs& in)
    {
        last_ = in;
        if (not (dt_s > 0.0))
            return;
        const double pd    = drain_power_w(t_, in);
        const double net_w = charge_power_w(t_, in) - pd;
        e_wh_ = std::clamp(e_wh_ + net_w * dt_s / 3600.0, 0.0, t_.capacity_wh);
        // Exponential average of the drain, solved exactly for an input held over dt, so it too is
        // independent of the sample rate. Starts at the first interval's drain, not at 0.
        p_avg_w_ = p_avg_w_.has_value() and tau_s_ > 0.0
                 ? pd + (*p_avg_w_ - pd) * std::exp(-dt_s / tau_s_)
                 : pd;
    }

    // The drain averaged over the last ~tau seconds; the instantaneous drain before any time elapsed.
    double avg_drain_w() const { return p_avg_w_.value_or(drain_power_w(t_, last_)); }

    double energy_wh() const { return e_wh_; }
    double soc() const { return t_.capacity_wh > 0.0 ? e_wh_ / t_.capacity_wh : 0.0; }

    Reading reading() const
    {
        Reading r;
        const double s   = soc();
        const double v   = t_.v_empty + (t_.v_full - t_.v_empty) * s;
        const double pd  = drain_power_w(t_, last_);
        const double pc  = charge_power_w(t_, last_);
        r.soc       = static_cast<float>(s);
        r.voltage_v = static_cast<float>(v);
        r.current_a = v > 0.0 ? static_cast<float>((pd - pc) / v) : 0.f;
        r.drain_w   = static_cast<float>(pd);
        // Time to empty at the AVERAGE drain, not the instantaneous one: the instantaneous drain follows
        // every CPU-load sample and every speed change, and dividing by it made a 10-hour estimate jump by
        // an hour from one second to the next. drain_w stays instantaneous (the learner needs the raw value).
        const double pa = avg_drain_w();
        r.ttg_s     = pa > 0.0 ? static_cast<float>(e_wh_ * 3600.0 / pa) : -1.f;
        r.charging  = last_.on_pad;
        return r;
    }

private:
    SimTruth t_;
    double   e_wh_;
    double   tau_s_;
    std::optional<double> p_avg_w_;
    Inputs   last_{};
};

// ── The charger's contact pad: a rectangle in the WEBOTS WORLD frame (the frame of the bridge's
// ground-truth pose), because "the robot is on the pad" is a simulator fact, not a belief. The size is
// the pad's physical size; contact = the robot's centre inside it.
struct Pad
{
    double x = 0.0, y = 0.0;          // centre, m
    double yaw = 0.0;                 // rad
    double size_x = 0.6, size_y = 0.6;  // full side lengths, m
};

inline bool on_pad(const Pad& p, double x, double y)
{
    const double dx = x - p.x, dy = y - p.y;
    const double c = std::cos(p.yaw), s = std::sin(p.yaw);
    const double lx = c * dx + s * dy, ly = -s * dx + c * dy;
    return std::abs(lx) <= 0.5 * p.size_x and std::abs(ly) <= 0.5 * p.size_y;
}

// ── Busy cores from /proc/stat ──────────────────────────────────────────────────────────────────────
// The aggregate "cpu " line: user nice system idle iowait irq softirq steal [guest guest_nice].
// idle + iowait are idle; guest is already counted inside user. Parsed with std::from_chars (locale-free).
struct CpuTimes
{
    std::uint64_t busy  = 0;
    std::uint64_t total = 0;
};

inline std::optional<CpuTimes> parse_proc_stat(std::string_view text)
{
    const auto pos = text.find("cpu ");
    if (pos == std::string_view::npos)
        return std::nullopt;
    const char* p   = text.data() + pos + 4;
    const char* end = text.data() + text.size();
    std::uint64_t f[8]{};
    int n = 0;
    while (n < 8)
    {
        while (p < end and *p == ' ')
            ++p;
        if (p >= end or *p == '\n')
            break;
        const auto [q, ec] = std::from_chars(p, end, f[n]);
        if (ec != std::errc{})
            return std::nullopt;
        p = q;
        ++n;
    }
    if (n < 4)
        return std::nullopt;
    CpuTimes t;
    for (int i = 0; i < n; ++i)
        t.total += f[i];
    const std::uint64_t idle = f[3] + (n > 4 ? f[4] : 0);
    t.busy = t.total - idle;
    return t;
}

// Busy cores between two samples: the busy fraction of the elapsed jiffies times the core count.
inline double busy_cores(const CpuTimes& prev, const CpuTimes& cur, unsigned ncores)
{
    if (cur.total <= prev.total or cur.busy < prev.busy)
        return 0.0;
    const double frac = static_cast<double>(cur.busy - prev.busy) / static_cast<double>(cur.total - prev.total);
    return std::clamp(frac, 0.0, 1.0) * static_cast<double>(ncores);
}

}  // namespace rc::battery
