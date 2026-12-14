#pragma once
// open_attempt.h — an `open` claim's existence evidence, judged against the door belief with its update delay (owner 12-14).
// Pure (std only): door_fit_state.h holds the term, the agent drives it, tests/test_open_attempt_llr.cpp checks it.
#include <algorithm>
#include <cmath>

namespace rc::door::core
{
/// ★AN OPEN ATTEMPT JUDGED AGAINST THE BELIEF, ALLOWING FOR ITS UPDATE DELAY (owner 12-14, tourDH_p1 door_3: the controller's
/// open timed out with door_open_prob 0.0, the claim was scored −3.00 against existence, and the belief read the leaf open
/// 2 s later — its loop was starved, one update every 2.4 s).
/// THE MODEL. After our request the leaf, if the door exists (D), stands open from `due` = request + |Δφ| / rate. What the
/// attempt is evidence of is what the BELIEF reads, p = its own P(open) — not the controller's verdict, which reads a published
/// value that lags the belief. The belief reads the leaf open only once it has looked at the swung leaf: with looks arriving
/// every τ (the measured interval between its leaf observations, the update-latency covariate) the expected number of looks at
/// the leaf since `due` is n = (t_last_look − due)/τ, and π = 1 − e^{−n} is P(it has had its look) (one look of an open leaf
/// against a shut prior moves the leaf channel by tens of nats: the live swing log-odds are +17..+45). So
///     P(reads shut | D) = (1 − π) + π e^{−ℓ},   P(reads shut | N) = 1,   P(reads open | D) / P(reads open | N) = e^{ℓ}
/// and the attempt's log-ratio, with the belief's p as soft evidence, is ln[p e^{ℓ} + (1 − p)((1 − π) + π e^{−ℓ})]:
/// +ℓ seen open, −ℓ shut after fresh looks (as before), 0 when the belief has not looked yet. It is LIVE — replaced, never
/// accumulated, as the belief updates — from the claim's end until the next actuation of this door (freeze), so the leaf
/// shut again later by our own close is not this attempt's evidence. No timer: the covariate is the belief's own looks.
[[nodiscard]] inline float open_attempt_live_llr(float p_open, double due_s, double last_obs_s, float obs_interval_s, float llr)
{
    const double p = std::isfinite(p_open) ? std::clamp(static_cast<double>(p_open), 0.0, 1.0) : 0.0;   // a probability
    const double n = (std::isfinite(obs_interval_s) and obs_interval_s > 0.0f and last_obs_s > due_s)
                         ? (last_obs_s - due_s) / static_cast<double>(obs_interval_s) : 0.0;   // no look since the swing ended: none
    const double pi = -std::expm1(-n);
    const double l = static_cast<double>(llr);
    return static_cast<float>(std::log(p * std::exp(l) + (1.0 - p) * ((1.0 - pi) + pi * std::exp(-l))));
}
struct OpenAttemptTerm
{
    bool  live = false;
    double due_s = 0.0;     // when the commanded swing ends (request + |Δφ| / rate), monotone seconds
    float applied = 0.0f;   // what this attempt has put into the ledger so far
    /// The claim ended (the controller's verdict is NOT read): returns the log-ratio to add now.
    float start(double due, float p_open, double last_obs_s, float obs_interval_s, float llr)
    {
        live = true;
        due_s = due;
        applied = 0.0f;
        return update(p_open, last_obs_s, obs_interval_s, llr);
    }
    /// Each cycle while live: the change to add (the term is replaced, never accumulated).
    float update(float p_open, double last_obs_s, float obs_interval_s, float llr)
    {
        if (not live) return 0.0f;
        const float now = open_attempt_live_llr(p_open, due_s, last_obs_s, obs_interval_s, llr);
        const float d = now - applied;
        applied = now;
        return d;
    }
    /// The next actuation of this door ends the attempt's window: its term stays as it is.
    void freeze() { live = false; }
};

}  // namespace rc::door::core
