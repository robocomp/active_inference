// class_factor_test — the class factor of existence (spec 2026-11-14 countable class existence, §3 and §9): a pure step
// function from the shape evidence Λ to L_cls, the worker-side apply_class_step that holds on an unmeasured cycle, and
// the product p_exists() = occupancy x class. Run: ./class_factor_test
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "countable_class_evidence.h"

using namespace rc::countable;
static int bad = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

static rc::exist::RemovalPolicy policy()
{
    rc::exist::RemovalPolicy p;
    p.logodds_max = 4.0f; p.removal_prob = 0.12f; p.remove_frames = 15.0f;
    return p;
}

int main()
{
    const float pi_cls = 0.8f, inh = 0.0f;   // inh: the cardinality rate (0 = the class declares none)

    // a shape the class argues against: L_cls falls below the removal boundary and the step says so
    {
        const auto s = class_factor_step({-40.0f}, {0.9f}, pi_cls, inh);
        CHECK(s.size() == 1 and s[0].L_cls < logit(0.05f) and s[0].argued_against);
    }
    // a good shape holds
    {
        const auto s = class_factor_step({5.0f}, {0.9f}, pi_cls, inh);
        CHECK(class_probability(s[0].L_cls) > 0.99f and not s[0].argued_against);
    }
    // VO1 (a): FIVE real, separated chairs (rate 4, pairwise P(one object) = 0): the weakest keeps a high existence. The old
    // distance-blind SingletonInhibition = 1 took up to 4 nats off it (the sum of the 4 stronger ones' p), the new model takes off
    // the cardinality's log(4/5)-ish share only.
    {
        const std::vector<float> lam{6.0f, 5.0f, 4.0f, 3.0f, 2.0f}, pp(5, 0.95f);
        const auto s = class_factor_step(lam, pp, pi_cls, 4.0f);
        const auto alone = class_factor_step({2.0f}, {0.95f}, pi_cls, 4.0f);
        const float old_loss = 4 * 0.95f;                                    // what SingletonInhibition = 1 subtracted
        const float loss = alone[0].L_cls - s[4].L_cls;
        std::printf("five chairs: weakest L_cls %.3f (alone %.3f), loss %.3f nats vs the old %.2f; p_cls %.3f\n", s[4].L_cls, alone[0].L_cls, loss,
                    old_loss, class_probability(s[4].L_cls));
        for (std::size_t i = 0; i < 5; ++i) CHECK(class_probability(s[i].L_cls) > 0.9f and not s[i].argued_against);
        CHECK(loss < 1.0f and old_loss > 3.0f);
        // exactly the model: E_m log(4/(m+1)) over the Poisson-binomial count of 4 others at 0.95 (m = 0 carries no term)
        double e = 0.0;
        const double q = 0.95, c[5] = {std::pow(1 - q, 4), 4 * q * std::pow(1 - q, 3), 6 * q * q * (1 - q) * (1 - q), 4 * q * q * q * (1 - q), std::pow(q, 4)};
        for (int m = 1; m <= 4; ++m) e += c[m] * (std::log(4.0) - std::log(double(m + 1)));
        CHECK(std::abs((s[4].L_cls - alone[0].L_cls) - float(e)) < 1e-4f);
        // the stronger instances' L does not depend on weaker ones
        const auto top = class_factor_step({6.0f}, {0.95f}, pi_cls, 4.0f);
        CHECK(std::abs(top[0].L_cls - s[0].L_cls) < 1e-6f);
    }
    // A person's answer (2026-12-27) replaces the shape evidence: the confirmed one is not excluded by a duplicate that looks better, the
    // duplicate is by it; a denied one goes whatever its shape; an answer elsewhere changes nobody else's arithmetic.
    {
        const float yes = 4.595f, nan = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> pp{0.99f, 0.99f}, same{0, 1.0f, 1.0f, 0};
        const auto s = class_factor_step({-20.0f, 9.0f}, pp, pi_cls, 4.0f, same, {yes, nan});
        CHECK(std::abs(s[0].L_cls - (logit(pi_cls) + yes)) < 1e-3f and not class_keep(s[1].L_cls));
        const auto d = class_factor_step({9.0f, 1.0f}, pp, pi_cls, 4.0f, same, {-yes, nan});
        CHECK(not class_keep(d[0].L_cls) and class_keep(d[1].L_cls));
        const auto n = class_factor_step({5.0f, 2.0f}, pp, pi_cls, 4.0f, {}, {nan, nan}), o = class_factor_step({5.0f, 2.0f}, pp, pi_cls, 4.0f);
        CHECK(n[0].L_cls == o[0].L_cls and n[1].L_cls == o[1].L_cls);
    }
    // VO1 (b): TWO hypotheses on the SAME cloud (P(one object) = 0.98): the weaker is excluded by the stronger's existence, the
    // stronger is untouched, and the pair resolves to one (the weaker is argued against; it would not at distance).
    {
        const std::vector<float> lam{5.0f, 1.0f}, pp{0.95f, 0.9f}, same{0, 0.98f, 0.98f, 0};
        const auto s = class_factor_step(lam, pp, pi_cls, 4.0f, same);
        const auto apart = class_factor_step(lam, pp, pi_cls, 4.0f);
        const auto first = class_factor_step({5.0f}, {0.95f}, pi_cls, 4.0f);
        std::printf("same cloud: weaker L_cls %.3f (argued %d) vs apart %.3f (argued %d)\n", s[1].L_cls, int(s[1].argued_against),
                    apart[1].L_cls, int(apart[1].argued_against));
        CHECK(s[1].argued_against and not apart[1].argued_against);
        CHECK(apart[1].L_cls - s[1].L_cls > 2.0f);
        CHECK(std::abs(s[0].L_cls - first[0].L_cls) < 1e-6f);
    }
    // VO1 (c): ONE HOOD per kitchen is strongly preferred by the cardinality prior (rate 0.05): a second, separated hood, which
    // the old model penalised by the same 0.95 nat as a 5th chair, loses over 3 nats; the first loses none.
    {
        const auto s = class_factor_step({5.0f, 2.0f}, {0.95f, 0.9f}, pi_cls, 0.05f);
        const auto alone = class_factor_step({2.0f}, {0.9f}, pi_cls, 0.05f);
        const auto first = class_factor_step({5.0f}, {0.95f}, pi_cls, 0.05f);
        const float loss = alone[0].L_cls - s[1].L_cls;
        std::printf("two hoods (rate 0.05): the second loses %.3f nats\n", loss);
        CHECK(std::abs(loss - 0.95f * (std::log(2.0f) - std::log(0.05f))) < 1e-3f and loss > 3.0f);
        CHECK(std::abs(first[0].L_cls - s[0].L_cls) < 1e-6f);
        CHECK(s[1].argued_against);
    }
    // no cardinality declared and no shared data: the siblings say nothing about each other
    {
        const auto s = class_factor_step({5.0f, 2.0f}, {0.95f, 0.9f}, pi_cls, 0.0f);
        const auto alone = class_factor_step({2.0f}, {0.9f}, pi_cls, 0.0f);
        CHECK(std::abs(s[1].L_cls - alone[0].L_cls) < 1e-6f);
    }
    // an unmeasured cycle changes nothing: not L_cls, not the debounce, not the logged Λ
    {
        rc::exist::ExistenceBelief cls(0.7f, 4.0f);
        rc::exist::RemovalDebounce deb; deb.streak = 3.0f;
        float lam = 1.25f;
        const bool removed = apply_class_step(cls, deb, lam, /*measured=*/false, /*warm=*/true, -40.0f,
                                              ClassStep{-9.0f, true}, policy());
        CHECK(not removed and cls.logodds() == 0.7f and deb.streak == 3.0f and lam == 1.25f);
    }
    // a measured cycle sets L_cls and the logged Λ; a warm, argued-against class eventually removes, a cold one never
    {
        rc::exist::ExistenceBelief cls(logit(pi_cls), 4.0f);
        rc::exist::RemovalDebounce deb; float lam = 0.0f;
        bool removed = false;
        for (int i = 0; i < 40 and not removed; ++i)
            removed = apply_class_step(cls, deb, lam, true, true, -40.0f, ClassStep{-9.0f, true}, policy());
        CHECK(removed and lam == -40.0f and cls.logodds() == -4.0f);
        rc::exist::ExistenceBelief cold(logit(pi_cls), 4.0f);
        rc::exist::RemovalDebounce deb2; float lam2 = 0.0f;
        for (int i = 0; i < 40; ++i)
            CHECK(not apply_class_step(cold, deb2, lam2, true, /*warm=*/false, -40.0f, ClassStep{-9.0f, true}, policy()));
        CHECK(deb2.streak == 0.0f);
    }
    // the product: occupancy 0.98 x class 0.02
    {
        // CountableInstance::p_exists() is exactly this (the instance header needs Qt/DSR, so it is tested here)
        rc::exist::ExistenceBelief occ(0.0f, 8.0f), cls(0.0f, 8.0f);
        occ.set(logit(0.98f)); cls.set(logit(0.02f));
        CHECK(std::abs(existence_product(occ, cls) - 0.0196f) < 1e-4f);
    }
    // class_keep: the class factor removes on its OWN evidence, sigma(L_cls) >= 1/2 (owner 12-25)
    {
        CHECK(class_keep(logit(0.8f)));      // a newborn at the prior
        CHECK(class_keep(0.0f));
        CHECK(not class_keep(-0.1f));
        CHECK(class_keep(NAN));
    }
    std::printf(bad ? "class_factor_test: %d FAILED\n" : "class_factor_test: OK\n", bad);
    return bad != 0;
}
