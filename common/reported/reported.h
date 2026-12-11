// Reported evidence (pure, stdlib only; shared by LTOM, door_concept and the chat). Spec:
// docs/superpowers/specs/2026-12-08-reported-evidence-design.md §1-§2.
// A person's report ("door_2 is shut", "the chair is gone") is one noisy observation whose strength is the
// speaker's reliability for that family of claims: a Beta count recomputed from dated outcomes, never a bare number.
#pragma once
#include <cmath>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace rc::reported
{
enum class Predicate { door_open, door_shut, gone, moved };
enum class Family { door, object };

inline Family family_of(Predicate p) { return p == Predicate::door_open or p == Predicate::door_shut ? Family::door : Family::object; }

struct Report { Predicate predicate = Predicate::gone; std::string target; };

inline const char* predicate_name(Predicate p)
{
    switch (p)
    {
        case Predicate::door_open: return "door_open";
        case Predicate::door_shut: return "door_shut";
        case Predicate::gone: return "gone";
        case Predicate::moved: return "moved";
    }
    return "gone";
}

// "door_shut|door_2", "gone|mem:41"
inline std::string encode_claim(const Report& r) { return std::string(predicate_name(r.predicate)) + "|" + r.target; }

inline std::optional<Report> decode_claim(std::string_view s)
{
    const auto bar = s.find('|');
    if (bar == std::string_view::npos) return std::nullopt;
    const std::string_view name = s.substr(0, bar), target = s.substr(bar + 1);
    if (target.empty()) return std::nullopt;
    for (const Predicate p : {Predicate::door_open, Predicate::door_shut, Predicate::gone, Predicate::moved})
        if (name == predicate_name(p)) return Report{p, std::string(target)};
    return std::nullopt;
}

// Beta(a, b) over "this speaker's report of this family is right". Generic prior Beta(4, 1): a speaker is trusted
// until shown otherwise. An outcome in [0, 1] is a soft count (1 = the report was right, 0 = wrong).
struct Reliability
{
    double a = 4, b = 1;
    double mean() const { return a / (a + b); }
    // The caller guarantees outcome is in [0, 1]; there is no clamp.
    void score(double outcome) { a += outcome; b += 1.0 - outcome; }
};

inline double logit(double p) { return std::log(p / (1.0 - p)); }
// Evidence a report carries, in nats: the speaker's log-odds of being right against the prior probability of the claim.
inline double report_llr(const Reliability& r, double prior_p = 0.5) { return logit(r.mean()) - logit(prior_p); }

// The prior plus the scored outcomes of ONE family (the caller gathers them from its dated records).
inline Reliability reliability(std::span<const double> outcomes)
{
    Reliability r;
    for (const double o : outcomes) r.score(o);
    return r;
}
}
