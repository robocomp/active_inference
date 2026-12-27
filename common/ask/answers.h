#pragma once
/*
 * answers.h - what a person has answered about one object, and what the robot's later views say against it (spec 2026-12-27
 * ask-when-unsure, design 4 and 5; plan 2).
 *
 * An answer is evidence folded ONCE. From then on the masks do not move the answered value; what they say against it is counted here,
 * per VIEW (as belief_history.h), and when the answer's log-odds of still being right fall below 0 it is CONTESTED: worth asking again.
 * A contested answer is still held. Nothing here undoes one.
 *
 * One view with Bayes factor bf ("the value is not what is held" : "it is") changes those log-odds by
 *       log( u + (1 - u) / bf ),       u = P(a view of this object misleads),
 * because a view that contradicts a right answer is a misleading one. u is the object's own: the mean rate at which it failed to explain
 * its views before the question, plus the views that contradicted this same answer when it was given before. No constant.
 * The evidence is that the object is no longer (or never was) as stated, and that can begin at any view: the best start is taken (a CUSUM),
 * so views that agree do not bank up trust against a later change.
 * A look without a novelty of its own (a detector's hit or miss from a view cell) goes through look_from: each place has ONE word, so a robot
 * swaying between two cells adds two. The place's own looks add up inside its word (they are told apart in time by their caller), again from the
 * best start, and the word is bounded by log u.
 * Pure, header-only.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "belief_history.h"

namespace rc::ask
{
enum class Asked { existence, cls, w, d, h, pose };
inline constexpr std::size_t kAsked = 6;

struct Answer
{
    bool   yes = true;                  // "it is a sofa", "it is there"; true for a stated value
    double value = 0.0, var = 0.0;      // a stated size (m) and the variance of its rounding
    double nats = 0.0;                  // the speaker's log-odds of being right
    std::uint64_t stamp = 0;            // the report's identity; the newer of two answers wins
    // kept by Answers
    double log_odds = 0.0;              // of the answer being right now
    double u = 0.5;                     // P(a view misleads), fixed when the answer is given
    double misled = 0.0;                // views that contradicted this same answer, given earlier
};

class Answers
{
public:
    void give(Asked q, Answer a, const BeliefHistory& hist)
    {
        auto& s = slot(q);
        a.misled = s and same(s->a, a) ? s->a.misled + s->against + s->open_against : 0.0;
        const double bad = double(hist.unexplained()) + a.misled;
        a.u = (1.0 + bad) / (2.0 + std::max(double(hist.views()) + a.misled, bad));
        a.log_odds = a.nats;
        s = Slot{.a = a, .committed = a.nats};
    }
    // One look: what the current view says NOW replaces what it said before; the share of the view that is new commits the old one.
    void look(Asked q, double novelty, double log_bf_against)
    {
        auto& s = slot(q);
        if (not s or not std::isfinite(log_bf_against)) return;
        const double n = std::clamp(novelty, 0.0, 1.0);
        s->committed = std::min(s->a.nats, s->committed + n * s->open);
        s->against += n * s->open_against;
        std::tie(s->open, s->open_against) = word(s->a.u, log_bf_against);
        s->a.log_odds = std::min(s->a.nats, s->committed + s->open);
    }
    // One look from `place`, `log_bf_against` GIVEN the looks before it. One question uses look or look_from, not both.
    void look_from(Asked q, int place, double log_bf_against)
    {
        auto& s = slot(q);
        if (not s or not std::isfinite(log_bf_against)) return;
        double sum = log_bf_against;
        std::erase_if(s->words, [&](const Word& w) { if (w.place == place) sum += std::max(0.0, w.sum); return w.place == place; });
        const auto [change, misleads] = word(s->a.u, sum);
        s->words.push_back({place, sum, change, misleads});
        s->a.log_odds = s->a.nats; s->against = 0.0;
        for (const auto& w : s->words) { s->a.log_odds = std::min(s->a.nats, s->a.log_odds + w.change); s->against += w.misleads; }
    }
    bool has(Asked q) const { return slot(q).has_value(); }
    const Answer* get(Asked q) const { const auto& s = slot(q); return s ? &s->a : nullptr; }
    bool contested(Asked q) const { const auto& s = slot(q); return s and s->a.log_odds < 0.0; }
    bool any() const { return std::ranges::any_of(slots_, [](const auto& s) { return s.has_value(); }); }
    void release(Asked q) { slot(q).reset(); }
    void relabel_quarter_turn() { std::swap(slot(Asked::w), slot(Asked::d)); }     // the same box, its sides renamed
    void absorb(const Answers& o)
    {
        for (std::size_t k = 0; k < kAsked; ++k)
            if (o.slots_[k] and (not slots_[k] or o.slots_[k]->a.stamp > slots_[k]->a.stamp)) slots_[k] = o.slots_[k];
    }

private:
    struct Word { int place = 0; double sum = 0.0, change = 0.0, misleads = 0.0; };
    struct Slot { Answer a; double committed = 0.0, open = 0.0, against = 0.0, open_against = 0.0; std::vector<Word> words{}; };
    // log(u + (1-u) e^-b) and the view's probability of being a misleading one, u e^b / (1 - u + u e^b), without overflow
    static std::pair<double, double> word(double u, double b)
    {
        const double x = std::log(u), y = std::log1p(-u) - b, m = std::max(x, y);
        const double change = m + std::log(std::exp(x - m) + std::exp(y - m));
        return {change, std::exp(x - change)};
    }
    // the same answer: equal words, and values that round to the same or the next step
    static bool same(const Answer& a, const Answer& b)
    { return a.yes == b.yes and (a.value - b.value) * (a.value - b.value) <= 12.0 * std::max(a.var, b.var); }
    std::optional<Slot>& slot(Asked q) { return slots_[std::size_t(q)]; }
    const std::optional<Slot>& slot(Asked q) const { return slots_[std::size_t(q)]; }
    std::array<std::optional<Slot>, kAsked> slots_{};
};

struct Scalar { double mean = 0.0, var = 0.0; };
// The marginal of a size once the person has stated it. What was held is right with probability 1 - u; otherwise it says nothing and only
// the class prior is known. The statement is weighed against both and the two posteriors are moment-matched. A Gaussian product with the
// held marginal alone would keep part of a confident error (1.90 +- 0.065 against a stated 1.05 +- 0.014).
inline Scalar answered_marginal(Scalar held, Scalar prior, double u, Scalar said)
{
    const auto post = [&](Scalar p) { const double k = p.var / (p.var + said.var); return Scalar{p.mean + k * (said.mean - p.mean), (1.0 - k) * p.var}; };
    const auto lz = [&](Scalar p) { const double v = p.var + said.var, e = said.mean - p.mean; return -0.5 * (e * e / v + std::log(v)); };
    const double a = std::log1p(-u) + lz(held), b = std::log(u) + lz(prior), m = std::max(a, b);
    const double w = std::exp(a - m) / (std::exp(a - m) + std::exp(b - m));
    const Scalar A = post(held), B = post(prior);
    const double mean = w * A.mean + (1.0 - w) * B.mean;
    return {mean, w * (A.var + (A.mean - mean) * (A.mean - mean)) + (1.0 - w) * (B.var + (B.mean - mean) * (B.mean - mean))};
}
}  // namespace rc::ask
