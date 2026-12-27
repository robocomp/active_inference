#pragma once
/*
 * belief_history.h - what an object's HISTORY says about how sure the robot should be of it (spec 2026-12-27 ask-when-unsure, design 1).
 * Two signals, both read by whoever asks the person, neither fed back into the belief:
 *   wander_sd()         how far the estimate has moved from view to view while the object stood still;
 *   unexplained_rate()  how often the held object failed to explain what was seen, so that a second object was born on it and merged
 *                       back. It finds the object that is steady and WRONG (acceptA1: an armchair held as a 1.9 m sofa).
 *
 * The unit is a VIEW, never a frame. A look carries its novelty a = 1 - rho_cam, the engine's own decorrelation of the viewpoint
 * (common/ai_belief/viewpoint.h): a parked robot has a = 0 and adds nothing, however long it stares. What the current view says is
 * held open, and is committed to the history by the fraction of the view the robot has left.
 * Pure, header-only. It reports quantities; there is no threshold here.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace rc::ask
{
enum Param { kW, kD, kH, kX, kY, kYaw, kParams };
using Estimate = std::array<float, kParams>;   // extents (m), centre (m, room frame), yaw (rad)

class BeliefHistory
{
public:
    // One measured update of the belief, from a view that is `novelty` in [0, 1] new since the last one.
    void look(float novelty, const Estimate& e)
    {
        if (has_)
        {
            const double a = std::clamp(double(novelty), 0.0, 1.0);
            views_ += a; unexplained_ += a * open_; open_ *= 1.0 - a;
            weight_ += a;
            for (int k = 0; k < kParams; ++k)
            {
                const double x = unwrapped(k, now_[k]);
                sum_[k] += a * x; sum2_[k] += a * x * x;
            }
        }
        else if (weight_ == 0.0) origin_yaw_ = e[kYaw];
        now_ = e; has_ = true;
    }
    // A newborn was merged into this object: from the current view, it did not explain what was seen.
    void merged_birth() { open_ = 1.0; }
    // The object really moved: where it was, and what it looked like from there, says nothing about instability now. Counts are kept.
    void moved() { weight_ = 0.0; sum_ = {}; sum2_ = {}; has_ = false; }
    // Another instance of the SAME object is merged into this one. Both were looked at by one robot from the same views, so the longer
    // history stands for both and the views are not counted twice.
    void absorb(const BeliefHistory& o)
    {
        const double u = std::max(unexplained_, o.unexplained_), open = std::max(open_, o.open_);
        if (o.views_ > views_)
        {
            const Estimate now = now_; const bool has = has_;
            *this = o;
            if (has) { now_ = now; has_ = true; }      // the kept object's estimate is the current one
        }
        unexplained_ = u; open_ = open;
    }

    // Views so far, the current one included (0: never seen).
    float views() const { return has_ or views_ > 0.0 ? float(1.0 + views_) : 0.f; }
    // Views from which the held object did not explain what was seen.
    float unexplained() const { return float(unexplained_ + open_); }
    // Mean of Beta(1 + unexplained, 1 + explained); 1/2 when nothing is known.
    float unexplained_rate() const { return (1.f + unexplained()) / (2.f + std::max(views(), unexplained())); }
    // Standard deviation of the estimate over the views; NaN with nothing but the current view: unknown, not "stable".
    Estimate wander_sd() const
    {
        Estimate s; s.fill(std::numeric_limits<float>::quiet_NaN());
        if (not has_ or not (weight_ > 0.0)) return s;
        const double W = weight_ + 1.0;
        for (int k = 0; k < kParams; ++k)
        {
            const double x = unwrapped(k, now_[k]), m = (sum_[k] + x) / W;
            s[k] = float(std::sqrt(std::max(0.0, (sum2_[k] + x * x) / W - m * m)));   // max: rounding of a zero variance
        }
        return s;
    }

private:
    double unwrapped(int k, float x) const   // yaw relative to the first one, so that +-pi is not a jump
    { return k == kYaw ? std::remainder(double(x) - origin_yaw_, 2.0 * std::numbers::pi) : double(x); }

    Estimate now_{}; bool has_ = false; double origin_yaw_ = 0.0;
    double views_ = 0.0, unexplained_ = 0.0, open_ = 0.0;           // committed views, of them unexplained; the current view's share
    double weight_ = 0.0; std::array<double, kParams> sum_{}, sum2_{};
};
}  // namespace rc::ask
