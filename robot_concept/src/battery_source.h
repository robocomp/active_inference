#pragma once
// ── WHERE THE BATTERY READING COMES FROM ([Battery] source = "sim" | "real") ─────────────────────────
// One interface so the node publisher never changes when a real readout replaces the simulator.
//   observe_motion / observe_load : the robot's own motion and machine load. The simulator integrates
//                                   them; a real pack measures its own drain and ignores them.
//   read()                        : the latest reading, or nullopt when there is none — and then the
//                                   publisher writes NOTHING (no placeholder numbers on the node).
// Thread use: observe_motion arrives on the Ice FullPose thread, observe_load and read() on the main
// thread, so SimBatterySource guards its state with a mutex.

#include "battery_sim.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace rc::battery
{

struct MotionSample
{
    std::uint64_t stamp_ms = 0;   // the producer's clock: SIMULATION time in Webots
    double v_mps   = 0.0;
    double w_radps = 0.0;
    double gt_x    = 0.0;         // ground-truth pose, world frame, m (simulation only)
    double gt_y    = 0.0;
    bool   has_gt  = false;
};

class BatterySource
{
public:
    virtual ~BatterySource() = default;
    virtual std::string_view name() const = 0;
    virtual void observe_motion(const MotionSample&) {}
    virtual void observe_load(double /*busy_cores*/) {}
    virtual std::optional<Reading> read() = 0;
};

class SimBatterySource final : public BatterySource
{
public:
    SimBatterySource(const SimTruth& t, const Pad& pad, double ttg_tau_s = 300.0) : sim_(t, ttg_tau_s), pad_(pad) {}

    std::string_view name() const override { return "sim"; }

    // Elapsed time from the stamps, never from call counts. The interval [prev, now] is integrated with
    // the inputs of the sample that OPENED it (zero-order hold).
    void observe_motion(const MotionSample& m) override
    {
        const std::scoped_lock lock(mtx_);
        if (have_prev_ and m.stamp_ms > prev_stamp_ms_)
            sim_.step(1e-3 * static_cast<double>(m.stamp_ms - prev_stamp_ms_), held_);
        held_.v_mps   = m.v_mps;
        held_.w_radps = m.w_radps;
        held_.on_pad  = m.has_gt and on_pad(pad_, m.gt_x, m.gt_y);
        held_.busy_cores = busy_cores_;
        if (not have_prev_ or m.stamp_ms > prev_stamp_ms_)
            prev_stamp_ms_ = m.stamp_ms;
        have_prev_ = true;
        sim_.step(0.0, held_);   // refresh the reading's inputs without elapsing time
    }

    void observe_load(double busy) override
    {
        const std::scoped_lock lock(mtx_);
        busy_cores_ = busy;
    }

    std::optional<Reading> read() override
    {
        const std::scoped_lock lock(mtx_);
        if (not have_prev_)
            return std::nullopt;   // no motion sample yet: no time has been observed to elapse
        return sim_.reading();
    }

private:
    std::mutex    mtx_;
    BatterySim    sim_;
    Pad           pad_;
    Inputs        held_{};
    double        busy_cores_ = 0.0;
    std::uint64_t prev_stamp_ms_ = 0;
    bool          have_prev_ = false;
};

// No real readout exists yet: says so once and reports nothing.
class RealBatterySource final : public BatterySource
{
public:
    std::string_view name() const override { return "real"; }
    std::optional<Reading> read() override
    {
        if (not warned_)
        {
            std::fprintf(stderr, "[Battery] source=real: no real battery readout is implemented; "
                                 "publishing nothing on the battery node\n");
            warned_ = true;
        }
        return std::nullopt;
    }
private:
    bool warned_ = false;
};

}  // namespace rc::battery
