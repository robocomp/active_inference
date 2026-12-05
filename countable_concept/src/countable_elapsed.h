// countable_elapsed.h — ET1: every per-step quantity of the object engine runs on ELAPSED TIME, not on a count of cycles.
//
// Two clocks, two different questions:
//
//   1. advance_belief_clock — "how much time has the belief's process noise to cover?" The belief diffuses (Σ += q̇·dt, the
//      permanence Poisson process moves it at rate r), so its predict must span the capture time that actually elapsed, whatever
//      the frame rate. The belief keeps its own clock on the CAPTURE stamps (pinned to capture time, not arrival), and a stale
//      cycle that ages it on the agent's clock advances that clock by what it aged, so no interval is ever counted twice.
//
//   2. EvidenceSpan — "how much is this look worth?" The counts the agent was calibrated with (Tracker.BirthFrames 8,
//      Model.ExistenceRemoveFrames 15, the existence log-odds per look) were set at the nominal stream period T₀
//      (Model.AI2AgeNominalDtS, 0.1 s). The mask detector's verdicts are strongly correlated frame to frame (measured
//      2026-12-05, feat/model-birth docs/superpowers/results/2026-12-05-mask-correlation.md, in-sample: lag-1 ρ 0.64–0.90 at the
//      159 ms dump spacing, still 0.37–0.78 at 1.6 s), so every frame interval the agent runs at (5–20 Hz) lies far inside the
//      detector's correlation time: two frames 50 ms apart are not two looks. Inside the correlation time the effective number of
//      independent looks grows with the TIME looked, not with the frames taken, so a look's weight is its span in nominal periods,
//      span = Δt / T₀ — and the old counts are re-expressed unchanged in nominal periods (8 → 0.8 s of looking, 15 → 1.5 s).
//      ⚠ Converted, not re-derived: the counts themselves were hand-set at T₀ and stay so; an effective-independent-looks model
//      (span = tanh(Δt/2T_c)/tanh(T₀/2T_c)) would need the detector's correlation time T_c as a configured quantity, which this
//      branch does not carry — flagged, PMB (feat/model-birth) replaces birth with that model later.
//      A look cannot claim more time than the stream showed it samples at: the span is min(Δt, previous Δt) / T₀, so one frame
//      after a stall is worth one ordinary frame, not the whole stall (⚠ a min, flagged: no constant enters, the bound is the
//      stream's own last interval, and at a steady rate of any frequency it is the identity Δt).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rc
{

// The belief's clock (capture ms). Returns the capture time (s) this frame's predict spans: −1 when unknown (no previous stamp, or
// an unstamped producer: one nominal period, the BASE predict); 0 for a capture at or before the clock (a second slice of the same
// frame, or time a stale cycle already aged in). Advances the clock to the capture.
inline float advance_belief_clock(std::uint64_t& clock_ms, std::uint64_t capture_ms)
{
    if (capture_ms == 0) return -1.0f;
    if (clock_ms == 0) { clock_ms = capture_ms; return -1.0f; }
    const float dt = capture_ms > clock_ms ? float(double(capture_ms - clock_ms) * 1e-3) : 0.0f;
    clock_ms = std::max(clock_ms, capture_ms);
    return dt;
}

// A look's worth in nominal periods (see 2. above). advance() once per NEW observation of the stream (a new capture stamp);
// a repeat of the same capture is worth 0.
struct EvidenceSpan
{
    std::uint64_t last_ms = 0;     // capture stamp of the previous observation
    double        prev_dt_s = -1;  // the stream's previous interval (s); < 0 ⇒ none yet
    float         span = 1.0f;     // the last advance()'s value

    // `nominal_s` = T₀. First observation (no previous stamp) or an unstamped producer (0): one nominal look, as BASE counted it.
    float advance(std::uint64_t capture_ms, float nominal_s)
    {
        if (capture_ms == 0 or not (nominal_s > 0.0f)) return span = 1.0f;
        if (last_ms == 0) { last_ms = capture_ms; return span = 1.0f; }
        if (capture_ms <= last_ms) return span = 0.0f;                         // the same capture again: no new look
        const double dt = double(capture_ms - last_ms) * 1e-3;
        const double used = prev_dt_s > 0.0 ? std::min(dt, prev_dt_s) : dt;   // a stall's frame is one ordinary frame
        last_ms = capture_ms;
        prev_dt_s = dt;
        return span = float(used / double(nominal_s));
    }
};

}  // namespace rc
