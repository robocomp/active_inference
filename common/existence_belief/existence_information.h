/*
 * existence_information.h — what ONE look is worth to the existence belief, in nats (EG1, 2026-12-09).
 *
 * Existence E ~ Bernoulli(p_exists) is a variable of the object's belief like its pose or its size, so a look that can
 * resolve it carries information about it like a look that can resolve the pose does. One look from a standpoint has a
 * binary outcome Y (a mask of this class arrives, or it does not), and its value is the expected entropy drop
 *
 *     I(E;Y) = H(p_exists) − E_y[ H(p_exists | y) ]  =  H(P(Y=1)) − p·H(P(Y=1|E=1)) − (1−p)·H(P(Y=1|E=0))
 *
 * with the likelihoods of the SAME model the existence update runs on:
 *   - P(detect | exists) at that standpoint is the detector envelope's P(detect) (rc::detect::p_detect, framing ×
 *     visibility), the factor the silhouette channel weights absence by (countable_existence.cpp);
 *   - p_false is the clutter rate (Model.ExistenceClutterProb, SensorModel::clutter_prob): a spurious mask fires
 *     whether or not the object is there, so P(Y=1 | E=1) = 1 − (1 − P(detect))(1 − p_false), P(Y=1 | E=0) = p_false.
 *
 * Properties that fall out of the model, with no constant of their own:
 *   - 0 ≤ I ≤ H(p_exists) ≤ ln 2;
 *   - P(detect) = 0 ⇒ both hypotheses predict the same outcome ⇒ I = 0 (a look that cannot resolve the object is worth
 *     nothing to its existence — the same statement as "absence weighted by P(detect)" in the update);
 *   - p_exists → 0 or 1 ⇒ I → 0, so a look that settled existence stops being offered by itself.
 *
 * It REPLACES the constant verification floor (Model.ExistenceVerifyGain = 5 nats, applied while a pixel-count surprise
 * exceeded Model.ExistenceVerifySurprise), which tied every object at 5, overrode the post-completion cooldown, and could
 * not fall after a good look (live run tour3c_p2, 2026-12-09: selection degenerated to nearest-first).
 *
 * Header-only, std only. EX1 (countable_concept): P(detect) is the agent's existence-update P_D through p_detect_at.
 * Pinned by countable_concept/tests/existence_look_info_test.cpp.
 */
#pragma once

#include <algorithm>
#include <functional>
#include <cmath>

namespace rc::exist
{

// H(Bernoulli(q)) in nats; H(0) = H(1) = 0.
inline double bernoulli_entropy_nats(double q)
{
    q = std::clamp(q, 0.0, 1.0);
    const auto h = [](double x) { return x > 0.0 ? -x * std::log(x) : 0.0; };
    return h(q) + h(1.0 - q);
}

// P(a mask of this class arrives | the object exists / does not exist) for one look at detection probability p_detect.
inline double p_fire_if_exists(double p_detect, double p_false)
{
    // = 1 − (1 − P(detect))(1 − p_false), written so that P(detect) = 0 gives p_false EXACTLY (then I = 0 exactly, not 1e-8)
    const double pd = std::clamp(p_detect, 0.0, 1.0);
    return pd + (1.0 - pd) * std::clamp(p_false, 0.0, 1.0);
}

// I(E;Y) in nats for one look: E ~ Bernoulli(p_exists), Y = detect / no detect at P(detect) = p_detect, clutter p_false.
inline float look_existence_information(float p_exists, float p_detect, float p_false)
{
    const double p  = std::clamp(static_cast<double>(p_exists), 0.0, 1.0);
    const double q1 = p_fire_if_exists(p_detect, p_false);
    const double q0 = std::clamp(static_cast<double>(p_false), 0.0, 1.0);
    // The same I(E;Y), written as the expected divergence of each hypothesis' prediction from the marginal:
    //   I = p·KL(q1 ‖ q̄) + (1−p)·KL(q0 ‖ q̄),  q̄ = P(Y=1) = q0 + p·(q1 − q0).
    // Equal to H(q̄) − p·H(q1) − (1−p)·H(q0), but each term is ≥ 0 and is EXACTLY 0 when q1 = q0 (P(detect) = 0), where the
    // entropy difference leaves a 1e-8 rounding residue.
    const double qbar = q0 + p * (q1 - q0);
    const auto kl = [qbar](double q)
    {
        double d = 0.0;
        if (q > 0.0)   d += q * std::log(q / qbar);
        if (q < 1.0)   d += (1.0 - q) * std::log((1.0 - q) / (1.0 - qbar));
        return d;
    };
    const double i = p * kl(q1) + (1.0 - p) * kl(q0);
    return static_cast<float>(std::max(0.0, i));   // the max only absorbs rounding in a KL that is ≥ 0 by Gibbs' inequality
}

// The existence half of a look's offer, as the planner carries it: the belief's P(exists) and the model's clutter rate.
// p_detect_at (optional, EX1 follow-up): the agent's OWN existence-update P_D of a look from a standpoint (x, y, yaw in the room
// frame), so the gain prices a look with the SAME P_D its update will weigh the outcome by. Set ⇒ the planner uses it in place of
// the envelope's framing P(detect) for the existence term (countable_planner.h); unset ⇒ the envelope's (agents not on EX1).
struct ExistenceLook
{
    float p_exists = 0.5f;
    float p_false  = 0.0f;
    std::function<float(float, float, float)> p_detect_at;
    float information(float p_detect) const { return look_existence_information(p_exists, p_detect, p_false); }
    float p_detect(float envelope_p_detect, float x, float y, float yaw) const
    {
        return p_detect_at ? p_detect_at(x, y, yaw) : envelope_p_detect;
    }
};

}  // namespace rc::exist
