// common/capture_clock/capture_clock.h — ONE time base for every elapsed-time quantity of an agent: CAPTURE time.
//
// ET1 (shared-engine, fix round 1, owner ruling 12-05). Every per-step quantity of the object engine — process noise, the
// permanence jump probability, the volatility memory, stale aging, birth and removal evidence, the settled run and the cooldown —
// runs on the time of the SCENE, which is the sensors' capture stamps (sim time under Webots, whatever the real-time factor).
// Never the agent's steady clock: at a real-time factor of 0.5 a steady-clock site would see twice the time the world did.
//
// Three pieces, deliberately small, read by the engine plumbing, the tracker's birth evidence and PMB alike:
//
//   StreamClock      — one stream's raw capture Δt (the last stamp, the last interval). No bound, no model: a primitive.
//   SceneClock       — the latest capture stamp seen on ANY stream: the agent's estimate of "now" in capture time, for the sites
//                      that need time to pass with no fresh frame of their own (stale aging, agent-side timeouts). It advances
//                      only with captures: a paused simulator, or every sensor dead, stops it — no capture, no elapsed scene time.
//   LookCorrelation  — what one LOOK of a correlated detector is worth. The detector's verdicts form an AR(1) process in capture
//                      time, ρ(Δt) = exp(−Δt / T_c). For a Markov (AR(1)) sequence the information a new look adds given the
//                      previous one is (1 − ρ)/(1 + ρ) = tanh(Δt / 2T_c) independent looks, and the first look of a stream adds 1
//                      (exactly: the Fisher information of a stationary AR(1) mean over n looks is 1 + Σ tanh(Δt_i / 2T_c)). So
//                      a look's share of N_eff depends only on the capture time since the previous look: unbiased under jitter
//                      (to the curvature of tanh), and right after a stall (the look after a gap ≫ T_c is nearly one whole
//                      independent look — more than an ordinary frame, never more than one).
//                      T_c comes from the MEASURED lag-1 correlation ρ at the measurement spacing Δt_m: T_c = −Δt_m / ln ρ
//                      (rc::capture::LookCorrelation::from_lag). ⚠ An in-sample sensor measurement (see the loader in the
//                      agent), not a tuned constant.
//
// The agents' counts (Tracker.BirthFrames, Model.ExistenceRemoveFrames, …) were set as a number of frames at the nominal period
// T₀. Their N_eff is 1 + (count − 1)·t₀ with t₀ = tanh(T₀ / 2T_c), so a look is worth, in those NOMINAL LOOKS,
//     span = 1                       for the first look (it is the count's own first frame: one independent look, by the model)
//     span = tanh(Δt / 2T_c) / t₀    for every later look,
// which keeps every threshold exactly where the count put it at the nominal rate (span ≡ 1 at Δt = T₀) and makes reaching it a
// question of N_eff, not of frames. T_c → 0 (independent looks) gives span ≡ 1 per look; T_c → ∞ gives span = Δt/T₀.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rc::capture
{

// One stream's raw capture interval. advance() once per NEW capture: returns the interval (s) since the previous capture, −1 when
// there is none (the first capture, or an unstamped producer), 0 for a capture at or before the previous one (a repeat).
struct StreamClock
{
    std::uint64_t last_ms = 0;    // the previous capture stamp (ms); 0 = none yet
    float         dt_s    = -1.0f;// the last interval advance() returned

    float advance(std::uint64_t stamp_ms)
    {
        if (stamp_ms == 0) return dt_s = -1.0f;
        if (last_ms == 0) { last_ms = stamp_ms; return dt_s = -1.0f; }
        if (stamp_ms <= last_ms) return dt_s = 0.0f;
        dt_s = float(double(stamp_ms - last_ms) * 1e-3);
        last_ms = stamp_ms;
        return dt_s;
    }
    void reset() { last_ms = 0; dt_s = -1.0f; }
};

// The latest capture stamp of any stream (ms) — capture time's "now". observe() every stamp the agent reads.
struct SceneClock
{
    std::uint64_t now_ms = 0;
    void observe(std::uint64_t stamp_ms) { now_ms = std::max(now_ms, stamp_ms); }
    // Capture time elapsed since `then_ms` (s); −1 when either is unknown, 0 when `then_ms` is not in the past.
    float since(std::uint64_t then_ms) const
    {
        if (now_ms == 0 or then_ms == 0) return -1.0f;
        return now_ms > then_ms ? float(double(now_ms - then_ms) * 1e-3) : 0.0f;
    }
};

// A detector's frame correlation in capture time (see the header). tc_s = 0 ⇒ independent looks.
struct LookCorrelation
{
    float tc_s = 0.0f;

    // From a measured lag-1 correlation ρ at the spacing lag_s: T_c = −lag_s / ln ρ. ρ ≤ 0 (or unmeasured) ⇒ independent (0).
    static LookCorrelation from_lag(float rho, float lag_s)
    {
        LookCorrelation c;
        if (rho > 0.0f and rho < 1.0f and lag_s > 0.0f) c.tc_s = -lag_s / std::log(rho);
        return c;
    }
    // Independent looks a look adds after `dt_s` of capture time since the previous one; dt_s < 0 (no previous look) ⇒ 1.
    float independent(float dt_s) const
    {
        if (dt_s < 0.0f) return 1.0f;
        if (not (tc_s > 0.0f)) return dt_s > 0.0f ? 1.0f : 0.0f;
        return std::tanh(dt_s / (2.0f * tc_s));
    }
    // The same in NOMINAL looks (frames at the nominal period T₀, the unit the agents' counts are written in): 1 for the first
    // look, tanh(Δt/2T_c) / tanh(T₀/2T_c) after. ≡ 1 at Δt = T₀ for every T_c.
    float nominal_span(float dt_s, float nominal_s) const
    {
        if (dt_s < 0.0f) return 1.0f;
        if (not (tc_s > 0.0f) or not (nominal_s > 0.0f)) return dt_s > 0.0f ? 1.0f : 0.0f;
        const float t0 = std::tanh(nominal_s / (2.0f * tc_s));
        return t0 > 0.0f ? std::tanh(dt_s / (2.0f * tc_s)) / t0 : 0.0f;
    }
};

}  // namespace rc::capture
