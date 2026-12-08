// countable_elapsed.h — ET1: the agent's elapsed-time plumbing, ALL on capture time (common/capture_clock/capture_clock.h).
//
// Fix round 1 (owner ruling 12-05, review I1): one clock. Every elapsed-time quantity runs on SCENE time — the producer's capture
// stamps mapped through its sim rate (rc::capture::SceneTime: the stamps are the producer's wall clock; sim time under Webots at any
// real-time factor, the identity on hardware) — never on the agent's steady clock. Every stamp handed to these is the RAW producer
// stamp; every interval is taken through the current mapping (fix round 3, C-a — the try68 rule):
//   - the belief's predict (process noise, jump probability, volatility memory)      BeliefClock::on_capture
//   - stale aging with no fresh frame: by the newest stamp of any stream            BeliefClock::on_stale(SceneTime)
//   - birth evidence, the per-instance look span, the existence channels' looks     rc::capture::LookHistory (the measured ACF)
//   - the agent-side timeouts in time (KStable's settled run, the epistemic cooldown) AgentClocks::tick (raw capture Δt / T₀)
// Nothing here reads a wall clock. (The CPU/tick timing reports, [timing], stay on the steady clock: they measure the agent, not
// the scene — kept separate, in tick_timing.h.)
//
// These are the functions the worker and the fitter call, kept free of DSR so elapsed_time_test drives the same code at any rate,
// any real-time factor, with latency and stalls (review M5).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "../../common/capture_clock/capture_clock.h"

namespace rc
{

// The belief's clock: the RAW producer stamp its predict has covered up to, and the scene-time epoch it was stored under (fix round
// 3, C-a: never a mapped stamp — every interval goes through SceneTime::interval_s with the current mapping).
struct BeliefClock
{
    std::uint64_t wall = 0;      // 0 = not started (or its epoch ended)
    std::uint32_t epoch = 0;

    // A fresh capture: the scene time its predict spans. −1 when unknown (scene time unknown, the first capture, an unstamped producer,
    // a new epoch: one nominal period, as BASE); 0 for a capture at or before the clock (a second slice of the same frame, or time
    // stale aging already covered). The clock moves to the capture.
    float on_capture(std::uint64_t capture_wall, const capture::SceneTime& st)
    {
        if (capture_wall == 0 or not st.known()) return -1.0f;
        if (wall == 0 or epoch != st.epoch) { wall = capture_wall; epoch = st.epoch; return -1.0f; }
        const double dt = st.interval_s(wall, capture_wall);
        if (capture_wall > wall) wall = capture_wall;
        return float(dt);
    }
    // A cycle with no fresh frame of this belief's own: the scene time since the clock up to the newest stamp of ANY stream, and the
    // clock moves there. 0 when nothing new was stamped (a paused simulator ages nothing); −1 when unknown or the clock is in an
    // earlier epoch (it then restarts at the next capture).
    float on_stale(const capture::SceneTime& st)
    {
        if (wall == 0 or not st.known()) return -1.0f;
        if (epoch != st.epoch) { wall = 0; return -1.0f; }
        const double dt = st.since(wall);
        if (dt > 0.0) wall = st.now_wall;
        return float(dt);
    }
};

// The worker's per-tick scene time and the tick span (KStable, cooldown). The look weights live per object and per channel
// (rc::capture::LookHistory), not here.
struct AgentClocks
{
    capture::SceneTime   scene;      // observe_twist() each (wall, sim) twist sample, observe_wall() every producer stamp read this tick
    std::uint64_t        tick_wall = 0;
    std::uint32_t        tick_epoch = 0;
    float tick_span = 0.0f;          // this tick's scene time / T₀; 0 when no new stamp arrived or scene time is unknown

    // Once per tick, after every stream has been observed: the scene time since the previous tick, in nominal periods.
    float tick(float nominal_s)
    {
        tick_span = 0.0f;
        if (not scene.known() or scene.now_wall == 0) return tick_span;
        if (tick_wall != 0 and tick_epoch == scene.epoch and nominal_s > 0.0f)
            tick_span = float(std::max(0.0, scene.interval_s(tick_wall, scene.now_wall))) / nominal_s;
        if (tick_epoch != scene.epoch or scene.now_wall > tick_wall) { tick_wall = scene.now_wall; tick_epoch = scene.epoch; }
        return tick_span;
    }
};

// FX2 (FX1 review M2/M4): a channel's frame weight for the fit — the nominal looks THIS capture adds on the instance's history for
// that channel, cached per capture so every use of the same capture (a second slice, the beam staged twice in a cycle) gets the same
// span, and an out-of-order capture gets ITS OWN span (what add() returned for it), never a guessed 1. Not countable (unknown scene
// time, an unstamped producer): 1, one nominal look (BASE).
struct FitLook
{
    std::uint64_t stamp = 0;     // the capture last weighed (raw wall ms); 0 = none
    std::uint32_t epoch = 0;
    float         span  = 1.0f;  // its weight
    float weigh(capture::LookHistory& h, std::uint64_t stamp_ms, const capture::SceneTime& st, const capture::LookAcf& acf)
    {
        if (stamp_ms == 0 or not st.known()) { h.add(stamp_ms, st, acf); return 1.0f; }   // add() only resets the history's span: nothing counts
        if (stamp_ms == stamp and epoch == st.epoch) return span;
        span = h.add(stamp_ms, st, acf); stamp = stamp_ms; epoch = st.epoch;
        return span;
    }
    float of(std::uint64_t stamp_ms, const capture::SceneTime& st) const   // the weight already recorded for this capture, else 1
    { return (stamp_ms != 0 and stamp_ms == stamp and epoch == st.epoch and st.known()) ? span : 1.0f; }
};

// FX1 (ET1 owner list, the detection_alive latch): "is the detector firing on this object" as a function of the SCENE time since its
// last fresh detection, evaluated EVERY tick (it used to be written only on a fresh update, where that time is 0, so it latched
// true). horizon_s = DetectionAliveMaxFrames × T₀ (⚠ a frame count at the nominal rate re-expressed as capture seconds, 40 → 4 s;
// the count itself was a hand choice). No detection yet, or the last one in an earlier epoch (a simulator restart): false. Scene
// time unknown: the previous value is HELD (do nothing rather than guess; the worker logs the unknown mode loudly).
inline bool detection_alive_at(const capture::SceneTime& st, std::uint64_t last_detection_ms, std::uint32_t last_detection_epoch,
                               double horizon_s, bool previous)
{
    if (last_detection_ms == 0) return false;
    if (not st.known()) return previous;
    if (last_detection_epoch != st.epoch) return false;
    const double since = st.since(last_detection_ms);
    if (since < 0.0) return previous;   // no scene "now" yet in this epoch
    return since < horizon_s;
}

// FX2 (FX1 review M3): the time since the last fresh detection, on the SCENE clock, consistently with detection_alive_at. since_s:
// 0 on the tick a detection arrived, else the scene seconds since its capture (−1: none in this epoch). periods: the same in NOMINAL
// periods, the unit the int attribute <class>_frames_since_detection and its readers (room_concept's freshness-as-precision scale in
// frames; the dashboard's staleness tint; fit_envelope's `fresh` label = 0) were written in — 0 ONLY on a detection tick, else
// ⌈since/T₀⌉ ≥ 1; 100000 (the old "never") when there is none. Scene time unknown: the previous values are held.
struct DetectionAge { float since_s = -1.0f; int periods = 100000; };
inline DetectionAge detection_age_at(const capture::SceneTime& st, std::uint64_t last_detection_ms, std::uint32_t last_detection_epoch,
                                     bool detected_this_tick, double nominal_s, DetectionAge previous)
{
    if (last_detection_ms == 0) return {};
    if (not st.known()) return previous;
    if (last_detection_epoch != st.epoch) return {};
    if (detected_this_tick) return {0.0f, 0};
    const double since = st.since(last_detection_ms);
    if (since < 0.0) return previous;
    const double p = nominal_s > 0.0 ? std::ceil(since / nominal_s - 1e-9) : 1.0;   // −1e-9: a since of exactly k·T₀ is k periods
    return {float(since), int(std::clamp(p, 1.0, 100000.0))};
}

}  // namespace rc
