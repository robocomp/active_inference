// countable_elapsed.h — ET1: the agent's elapsed-time plumbing, ALL on capture time (common/capture_clock/capture_clock.h).
//
// Fix round 1 (owner ruling 12-05, review I1): one clock. Every elapsed-time quantity runs on the sensors' capture stamps — sim
// time under Webots at any real-time factor — never on the agent's steady clock:
//   - the belief's predict (process noise, jump probability, volatility memory)      BeliefClock::on_capture
//   - stale aging with no fresh frame: by the latest capture-time estimate           BeliefClock::on_stale(SceneClock)
//   - birth evidence, the per-instance look span, the existence evaluation span      LookSpan (the detector's AR(1) correlation)
//   - the agent-side timeouts in time (KStable's settled run, the epistemic cooldown) AgentClocks::tick (raw capture Δt / T₀)
// Nothing here reads a wall clock. (The CPU/tick timing reports, [timing], stay on the steady clock: they measure the agent, not
// the scene — kept separate, in tick_timing.h.)
//
// These are the functions the worker and the fitter call, kept free of DSR so elapsed_time_test drives the same code at any rate,
// any real-time factor, with latency and stalls (review M5).
#pragma once

#include <cstdint>
#include "../../common/capture_clock/capture_clock.h"

namespace rc
{

// The belief's clock (capture ms): the instant its predict has covered up to.
struct BeliefClock
{
    std::uint64_t ms = 0;   // 0 = not started

    // A fresh capture: the capture time its predict spans. −1 when unknown (the first capture, an unstamped producer: one nominal
    // period, as BASE); 0 for a capture at or before the clock (a second slice of the same frame, or time stale aging already
    // covered). The clock moves to the capture.
    float on_capture(std::uint64_t capture_ms)
    {
        if (capture_ms == 0) return -1.0f;
        if (ms == 0) { ms = capture_ms; return -1.0f; }
        const float dt = capture_ms > ms ? float(double(capture_ms - ms) * 1e-3) : 0.0f;
        if (capture_ms > ms) ms = capture_ms;
        return dt;
    }
    // A cycle with no fresh frame of this belief's own: the capture time elapsed since the clock by the latest capture of ANY stream
    // (the scene's "now"), and the clock moves there. 0 when nothing new was captured (a paused simulator ages nothing); −1 when the
    // clock has not started (nothing to age).
    float on_stale(const capture::SceneClock& scene)
    {
        if (ms == 0) return -1.0f;
        const float dt = scene.since(ms);
        if (dt > 0.0f) ms = scene.now_ms;
        return dt;
    }
};

// A correlated detector's look, in NOMINAL looks (capture_clock.h, LookCorrelation::nominal_span): 1 for the stream's first look,
// tanh(Δt/2T_c)/tanh(T₀/2T_c) after, 0 for a repeated capture.
struct LookSpan
{
    capture::StreamClock clock;
    float span = 0.0f;   // the last advance()'s value
    float advance(std::uint64_t capture_ms, const capture::LookCorrelation& corr, float nominal_s)
    {
        return span = corr.nominal_span(clock.advance(capture_ms), nominal_s);
    }
};

// The worker's per-tick spans, one capture time base.
struct AgentClocks
{
    capture::SceneClock scene;   // the latest capture stamp of any stream (observe() every stamp read this tick)
    capture::StreamClock tick_clock;
    LookSpan mask_look;          // the mask stream (birth evidence, the changed-object ghosts)
    float tick_span = 0.0f;      // this tick's capture time / T₀ (KStable, cooldown); 0 when no new capture

    // Once per tick, after every stream has been observed: the capture time since the previous tick, in nominal periods.
    float tick(float nominal_s)
    {
        const float dt = tick_clock.advance(scene.now_ms);
        return tick_span = (dt > 0.0f and nominal_s > 0.0f) ? dt / nominal_s : 0.0f;
    }
};

}  // namespace rc
