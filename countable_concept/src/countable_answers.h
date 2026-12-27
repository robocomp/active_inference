// countable_answers.h - a person's answer about ONE object (common/reported, family `confirmation`) becomes a change of its belief, and
// the later views are weighed against it (spec 2026-12-27 ask-when-unsure, design 4 and 5; plan 2). The agent and the tracker replay call
// the same functions. Templates over the instance's fields (node_name, ai2_initialized, ai2_belief, answers, carried, answer_turns,
// history, existence, class_belief, class_lambda, class_view_base, label_prior_L), as countable_tracker_cycle.h's.
//
//   apply_answer      the ONE place where a claim is folded in, once
//   weigh_update      after a measured update: what this view says against a stated size; a confirmed pose follows a real move
//   weigh_class       on a class-factor cycle: the change of Λ since the view began; returns what class_factor_step is told
//   weigh_existence   on a look: the look's own log ratio, one per view cell
//   carry, restate    the answers pass to the survivor of a merge, and wait for its belief if it has none yet
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <print>
#include <string>
#include <string_view>

#include "countable_belief.h"
#include "countable_class_evidence.h"
#include "../../common/ask/answers.h"
#include "../../common/reported/reported.h"

namespace rc::countable
{
struct AnswerContext
{
    double nats = 0.0;                // the speaker's log-odds of being right (rc::reported::report_llr)
    std::uint64_t stamp = 0;          // the report's identity: the newer of two answers to one question wins
    std::string_view own_class;       // the class this agent owns ("sofa")
    ClassShapePrior prior;            // its size prior: what is known of a size when the value held is not to be believed
};

// θ's index of a stated size (θ = cx, cy, H, w, depth, yaw)
inline constexpr int dof_of(rc::ask::Asked q)
{ return q == rc::ask::Asked::w ? 3 : q == rc::ask::Asked::d ? 4 : q == rc::ask::Asked::h ? 2 : -1; }
inline constexpr std::array kPoseDofs{0, 1, 5};
inline constexpr std::array kSizes{rc::ask::Asked::w, rc::ask::Asked::d, rc::ask::Asked::h};

// The belief may rename its sides (a quarter turn of the yaw mode); the answers' names follow.
template <class Inst> void follow_turns(Inst& in)
{
    const int k = in.ai2_belief.quarter_turns();
    if ((k - in.answer_turns) % 2 != 0) in.answers.relabel_quarter_turn();
    in.answer_turns = k;
}

// An answered factor restarts from its prior with the answer's nats: what the frames had counted is what the question doubted.
template <class Inst> void state_class(Inst& in)
{
    const auto* a = in.answers.get(rc::ask::Asked::cls);
    in.class_belief.set_max(std::numeric_limits<float>::infinity());
    in.class_belief.set(in.label_prior_L + float(a->yes ? a->nats : -a->nats));
}
template <class Inst> void state_existence(Inst& in)
{   // prior log-odds 0: as a newborn's
    const auto* a = in.answers.get(rc::ask::Asked::existence);
    in.existence.set_max(std::numeric_limits<float>::infinity());
    in.existence.set(float(a->yes ? a->nats : -a->nats));
}

// Folds one answer in. false = refused (nothing changed), with the reason in the log.
template <class Inst> bool apply_answer(Inst& in, const rc::reported::Report& r, const AnswerContext& c)
{
    using rc::reported::Predicate;
    using rc::ask::Asked;
    const auto refuse = [&](const char* why)
    { std::print("[{}] [answer] REFUSED {}: {}\n", in.node_name, rc::reported::encode_claim(r), why); return false; };
    const std::string_view target = r.target;
    const auto hash = target.find('#');
    if (target.substr(0, hash) != in.node_name) return refuse("it is about another object");
    if (not std::isfinite(c.nats)) return refuse("no reliability for its speaker");
    rc::ask::Answer a{.yes = true, .nats = c.nats, .stamp = c.stamp};
    const auto done = [&] { std::print("[{}] [answer] {} taken ({:.2f} nats)\n", in.node_name, rc::reported::encode_claim(r), c.nats); return true; };
    if (in.ai2_initialized) follow_turns(in);
    switch (r.predicate)
    {
        case Predicate::is_a: case Predicate::is_not:
        {
            const std::string_view cls = hash == std::string_view::npos ? std::string_view{} : target.substr(hash + 1);
            if (cls.empty()) return refuse("it names no class");
            const bool own = cls == c.own_class, is = r.predicate == Predicate::is_a;
            if (not own and not is) return refuse("it denies a class this agent does not claim");
            a.yes = own and is;                                        // "it is an armchair" is a no to "is it a sofa?"
            in.answers.give(Asked::cls, a, in.history);
            in.class_view_base = std::numeric_limits<float>::quiet_NaN();
            state_class(in);
            return done();
        }
        case Predicate::exists: case Predicate::not_there:
            a.yes = r.predicate == Predicate::exists;
            in.answers.give(Asked::existence, a, in.history);
            state_existence(in);
            return done();
        case Predicate::size:
        {
            const auto z = rc::reported::decode_size(r.target);
            if (not z) return refuse("not a size");
            const Asked q = z->dof == 'w' ? Asked::w : z->dof == 'd' ? Asked::d : Asked::h;
            const int i = dof_of(q);
            if (not in.ai2_initialized or not in.ai2_belief.can_confirm()) return refuse("this belief cannot hold a stated value");
            if (q == Asked::h and in.ai2_belief.params().span().hangs()) return refuse("a hanging body's vertical extent is its class's");
            a.value = z->value_m; a.var = z->rounding_m * z->rounding_m / 12.0;   // rounded to the nearest: uniform over the rounding
            in.answers.give(q, a, in.history);
            const auto var = [](float s, float fit) { return double(s) * s + double(fit) * fit; };
            const auto& p = c.prior;
            const rc::ask::Scalar prior = q == Asked::w ? rc::ask::Scalar{p.w_mean, var(p.w_std, p.w_fit_std)}
                                        : q == Asked::d ? rc::ask::Scalar{p.h_mean, var(p.h_std, p.h_fit_std)}
                                                        : rc::ask::Scalar{p.H_mean, var(p.H_std, p.H_fit_std)};
            const rc::ask::Scalar held{double(in.ai2_belief.state().vec()(i)), double(in.ai2_belief.covariance()(i, i))};
            const auto m = rc::ask::answered_marginal(held, prior, in.answers.get(q)->u, {a.value, a.var});
            in.ai2_belief.confirm(i, m.mean, m.var);
            in.class_view_base = std::numeric_limits<float>::quiet_NaN();   // the step this makes in Λ is the person's, not the view's
            return done();
        }
        case Predicate::pose_ok:
            if (not in.ai2_initialized or not in.ai2_belief.can_confirm()) return refuse("this belief cannot hold a stated value");
            in.answers.give(Asked::pose, a, in.history);
            for (const int i : kPoseDofs) in.ai2_belief.confirm(i, in.ai2_belief.state().vec()(i), in.ai2_belief.covariance()(i, i));
            return done();
        case Predicate::pose_off:
        {   // it does not say where: the place becomes as uncertain as at a birth, the means stay, and the next looks decide
            if (not in.ai2_initialized or not in.ai2_belief.can_confirm()) return refuse("this belief cannot hold a stated value");
            in.answers.release(Asked::pose);
            const auto v0 = in.ai2_belief.prior_cov_diag();
            for (const int i : kPoseDofs)
                in.ai2_belief.confirm(i, in.ai2_belief.state().vec()(i), std::max(double(v0(i)), double(in.ai2_belief.covariance()(i, i))));
            for (const int i : kPoseDofs) in.ai2_belief.release(i);
            return done();
        }
        case Predicate::door_open: case Predicate::door_shut: case Predicate::gone: case Predicate::moved: break;
    }
    return refuse("not an answer about an object");
}

// What this update says against a confirmed pose: displaced along one of its axes (any of them as likely), or not. The engine's own move
// posterior cannot say it: its third explanation, one frame of another object's mask, is told from a move by the NEXT frame, after the
// belief has followed, and a held pose never follows. Here the views tell them apart.
inline double pose_against(const CountableBelief& b)
{
    double m = -std::numeric_limits<double>::infinity(), sum = 0.0;
    for (const int i : kPoseDofs) if (const double l = b.last_against(i); std::isfinite(l)) m = std::max(m, l); else return std::numeric_limits<double>::quiet_NaN();
    for (const int i : kPoseDofs) sum += std::exp(b.last_against(i) - m);
    return m + std::log(sum / double(kPoseDofs.size()));
}

// After a measured update from a view `novelty` in [0, 1] new since the last one. true = a confirmed pose was given up: it moved.
template <class Inst> bool weigh_update(Inst& in, double novelty)
{
    if (not in.answers.any()) return false;
    follow_turns(in);
    for (const auto q : kSizes)
        if (in.answers.has(q)) in.answers.look(q, novelty, in.ai2_belief.last_against(dof_of(q)));
    if (not in.answers.has(rc::ask::Asked::pose)) return false;
    in.answers.look(rc::ask::Asked::pose, novelty, pose_against(in.ai2_belief));
    // a stated size that is contested is asked again and held; a place that is probably no longer the one confirmed is simply an old one
    if (not in.answers.contested(rc::ask::Asked::pose) and not (in.ai2_belief.last_jump_p() > 0.5)) return false;
    for (const int i : kPoseDofs) in.ai2_belief.release(i);           // its class and its size stay: a move is no contradiction of them
    in.answers.release(rc::ask::Asked::pose);
    in.history.moved();
    std::print("[{}] [answer] it has moved: the confirmed pose is given up\n", in.node_name);
    return true;
}

// The class factor's cycle: `lambda` is this cycle's Λ, in.class_lambda still the previous one's. Returns the answer's signed nats for
// class_factor_step, NaN when nobody answered. Λ is a total over all views, so the current view's own word is its change since it began.
template <class Inst> float weigh_class(Inst& in, float lambda, bool measured, double novelty)
{
    const auto* a = in.answers.get(rc::ask::Asked::cls);
    if (a == nullptr) return std::numeric_limits<float>::quiet_NaN();
    if (measured)
    {
        if (std::isnan(in.class_view_base)) in.class_view_base = lambda;
        else
        {
            in.class_view_base += float(std::clamp(novelty, 0.0, 1.0)) * (in.class_lambda - in.class_view_base);
            const double d = double(lambda) - in.class_view_base;
            in.answers.look(rc::ask::Asked::cls, novelty, a->yes ? -d : d);
        }
    }
    return float(a->yes ? a->nats : -a->nats);
}

// One look at an object whose existence was answered. The view is the detector's view cell: a miss measures nothing, so there is no ρ.
template <class Inst> void weigh_existence(Inst& in, int cell, double look_llr)
{
    const auto* a = in.answers.get(rc::ask::Asked::existence);
    if (a == nullptr or cell < 0) return;
    in.answers.look_from(rc::ask::Asked::existence, cell, a->yes ? -look_llr : look_llr);
}

// The answers of one instance with the marginals they led to, and the yaw their sides are named by.
struct CarriedAnswers
{
    rc::ask::Answers answers;
    std::array<std::optional<CountableBelief::Stated>, 6> stated{};
    float yaw = std::numeric_limits<float>::quiet_NaN();
};
template <class Inst> CarriedAnswers carried_of(Inst& in)
{
    if (not in.ai2_initialized) { CarriedAnswers c = in.carried.value_or(CarriedAnswers{}); c.answers = in.answers; return c; }
    follow_turns(in);
    CarriedAnswers c{.answers = in.answers, .yaw = in.ai2_belief.state().yaw};
    for (int i = 0; i < 6; ++i) c.stated[std::size_t(i)] = in.ai2_belief.stated(i);
    return c;
}
// `from`'s answers go to `in`, the same object: the newer of two answers to one question stands.
template <class Inst> void take_answers(Inst& in, CarriedAnswers from)
{
    using rc::ask::Asked;
    if (not from.answers.any()) return;
    CarriedAnswers to = carried_of(in);
    if (std::isfinite(to.yaw) and std::isfinite(from.yaw))
    {
        const int k = int(std::lround(std::remainder(double(to.yaw) - from.yaw, 2.0 * M_PI) / (0.5 * M_PI)));
        if (k % 2 != 0)
        {   // the two beliefs name the same sides differently
            from.answers.relabel_quarter_turn();
            std::swap(from.stated[3], from.stated[4]);
            if (from.stated[5]) from.stated[5]->mean = std::remainder(from.stated[5]->mean + k * 0.5 * M_PI, 2.0 * M_PI);
        }
    }
    else if (not std::isfinite(to.yaw)) to.yaw = from.yaw;
    const auto wins = [&](Asked q)
    { const auto *n = from.answers.get(q), *o = to.answers.get(q); return n and (not o or n->stamp > o->stamp); };
    const bool cls = wins(Asked::cls), ex = wins(Asked::existence);
    for (const auto q : kSizes) if (wins(q)) to.stated[std::size_t(dof_of(q))] = from.stated[std::size_t(dof_of(q))];
    if (wins(Asked::pose)) for (const int i : kPoseDofs) to.stated[std::size_t(i)] = from.stated[std::size_t(i)];
    to.answers.absorb(from.answers);
    in.answers = to.answers;
    in.class_view_base = std::numeric_limits<float>::quiet_NaN();
    if (cls) state_class(in);
    if (ex) state_existence(in);
    if (not in.ai2_initialized) { in.carried = to; return; }           // restate() when its belief is born
    in.answer_turns = in.ai2_belief.quarter_turns();
    for (int i = 0; i < 6; ++i)
        if (const auto& s = to.stated[std::size_t(i)]; s and not in.ai2_belief.confirm(i, s->mean, s->var))
            std::print("[{}] [answer] this belief cannot hold a stated value: DOF {} is estimated\n", in.node_name, i);
}
// The belief of `in` has just been born: what was stated while it had none is stated to it now.
template <class Inst> void restate(Inst& in)
{
    in.answer_turns = in.ai2_belief.quarter_turns();
    if (not in.carried) return;
    CarriedAnswers c = *in.carried;
    c.answers = in.answers;                                           // their ledgers went on meanwhile
    in.carried.reset();
    in.answers = {};
    take_answers(in, c);
}
}  // namespace rc::countable
