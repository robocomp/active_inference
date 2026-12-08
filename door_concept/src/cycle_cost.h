// Per-cycle cost accounting for compute() — the agent's proprioception of WHERE its period goes.
//
// Diagnosis PF2 (task-PF2-report.md): door_concept's Period grew within a run (100 -> ~175 ms) and the suspects were
// per-cycle graph reads that scale with the object/box nodes in the SHARED graph. This is the measurement, kept
// permanently: one scoped steady_clock timer per site, summed per window (~1 s, the cadence of the FPS line) and
// printed ON that line as  `[cost ms/cycle: obst=.. sensor=.. remember=.. looks=.. epist=.. core=.. | n_obj=.. n_box=..]`.
// Cost of the instrument itself: two steady_clock reads per site, ~25 ns each.
#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <string>

namespace rc::door
{

class CycleCost
{
public:
    enum Site : std::size_t { Obstacles, Sensor, Remember, Looks, Epistemic, CoreStep, Total, kSites };
    static constexpr std::array<const char*, kSites> kNames{"obst", "sensor", "remember", "looks", "epist", "core", "total"};
    using Clock = std::chrono::steady_clock;

    struct Scope
    {
        CycleCost& c; Site s; Clock::time_point t0 = Clock::now();
        Scope(CycleCost& cc, Site site) : c(cc), s(site) {}
        ~Scope() { c.acc_[s] += Clock::now() - t0; }
        Scope(const Scope&) = delete; Scope& operator=(const Scope&) = delete;
    };

    void end_cycle() { ++cycles_; }
    // The node counts the obstacle walk saw (a free by-product of it; nothing else counts them).
    void note_nodes(std::size_t n_objects, std::size_t n_boxes) { n_obj_ = n_objects; n_box_ = n_boxes; }
    // The summary of the last COMPLETED window; rolls the window when >= 1 s has elapsed.
    const std::string& text()
    {
        const auto now = Clock::now();
        if (cycles_ > 0 and now - window_start_ >= std::chrono::seconds(1))
        {
            std::string s = "[cost ms/cycle:";
            for (std::size_t i = 0; i < kSites; ++i)
                s += std::format(" {}={:.1f}", kNames[i], std::chrono::duration<double, std::milli>(acc_[i]).count() / double(cycles_));
            s += std::format(" | n_obj={} n_box={}]", n_obj_, n_box_);
            last_ = std::move(s);
            acc_.fill(Clock::duration::zero());
            cycles_ = 0;
            window_start_ = now;
        }
        return last_;
    }
    // Cumulative-window read for tests / tools (ms per cycle of a site since the last roll).
    double ms_per_cycle(Site s) const
    { return cycles_ ? std::chrono::duration<double, std::milli>(acc_[s]).count() / double(cycles_) : 0.0; }

private:
    std::array<Clock::duration, kSites> acc_{};
    std::uint64_t cycles_ = 0;
    std::size_t n_obj_ = 0, n_box_ = 0;
    Clock::time_point window_start_ = Clock::now();
    std::string last_;
};

}   // namespace rc::door
