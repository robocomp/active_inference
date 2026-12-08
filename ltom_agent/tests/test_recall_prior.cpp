// RO3: what a remembered object is worth when a newborn appears on its spot.
//
// The failure (store2 pass 1 chair_24, pass 2 chair_26/27): a real, stationary chair is seen for minutes; its owner's
// present-tense P(exists) flaps between the existence clamps (sigmoid(+-4)) while the chair never moves; the life ends
// (the robot leaves the room) on a dip. ltom kept only that LAST statement, 0.0177, so when the chair was born again
// 0.07 m from its keyframe the recall MAP chose "new" (posterior 0.61 vs 0.39) and the store got a duplicate.
//
// The truth here is not the model's prior: the chair is REAL and stationary; the owner's statements come from a
// two-state flapping process (seen / dip) with a per-seed dip fraction, and every life is forced to END on a dip,
// as both logged deaths did. The newborn sits at the logged offset. End to end through the real code:
// Repertory::observe (statements) -> death -> select_recalls -> rc::recall::decide.
#include "../src/recall_select.h"
#include "../src/repertory.h"
#include "../src/repertory_io.h"

#include "../../common/recall_match/recall_match.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <unistd.h>

#include <filesystem>

#include <cmath>
#include <cstdio>
#include <optional>
#include <print>
#include <random>

using namespace ltom;

static int failures = 0;
#define CHECK(c) do { if (not (c)) { std::println(stderr, "FAIL {}:{}: {}", __FILE__, __LINE__, #c); ++failures; } } while (0)

constexpr std::uint32_t kOwner = 20;
constexpr std::int64_t kGrace = 3000;
constexpr std::int64_t kPollMs = 500;                       // ltom's poll
constexpr float kSeen = 0.9820138f * 0.9820138f;            // occupancy x class, both at +4 (the logged 0.9643)
constexpr float kDip  = 0.9820138f * 0.0179862f;            // one factor at -4 (the logged 0.01766)
constexpr float kRoom2AreaM2 = 31.8f;                        // room_2's polygon (ltsm layout, store2 p1)
constexpr float kDetectionNoiseM = 0.2f;                     // chair Tracker.DetectionNoiseM
const std::vector<std::string> kChairs{"chair"};

static Sighting chair_at(std::uint64_t uid, double x, double y, float exist)
{
    Sighting s;
    s.uid = uid; s.cls = "chair"; s.name = "chair_" + std::to_string(uid & 0xff); s.room_key = 2;
    s.pose = Pose2{x, y, -1.58, 0.0207, 0.0379, 0.01};      // chair_21's logged variances
    s.w = 0.48f; s.d = 0.48f; s.h = 0.94f; s.born_ms = 100;
    s.exist_prob = exist;
    return s;
}

// One life of the owner's statements: a two-state Markov chain (seen <-> dip) with stationary dip fraction q, the
// last `tail` polls forced to the dip. Returns the time after the last poll.
static std::int64_t live_a_life(Repertory& r, std::uint64_t uid, double x, double y, int polls, double q, int tail,
                                std::mt19937& rng, std::int64_t t, double* true_mean = nullptr)
{
    double sum = 0.0;
    // switching rates chosen so the dwell in each state is a few seconds (the logged flaps last 3-15 s)
    const double leave_seen = 0.1 * q / (1.0 - q), leave_dip = 0.1;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    bool dip = u(rng) < q;
    for (int i = 0; i < polls; ++i, t += kPollMs)
    {
        if (i >= polls - tail) dip = true;
        else if (u(rng) < (dip ? leave_dip : leave_seen)) dip = not dip;
        sum += dip ? kDip : kSeen;
        const std::vector<Sighting> v{chair_at(uid, x, y, dip ? kDip : kSeen)};
        r.observe(v, {kOwner}, {uid}, t);
    }
    // the life ends: the node disappears with the owner still running (left behind / removed)
    r.observe({}, {kOwner}, {}, t);
    r.observe({}, {kOwner}, {}, t + kGrace + 1);
    if (true_mean) *true_mean = sum / polls;
    return t + kGrace + 1;
}

static rc::recall::Decision decide_newborn(const Repertory& r, Eigen::Vector2f newborn, std::uint64_t* best_uid = nullptr,
                                           std::optional<double> prior_override = std::nullopt)
{
    const auto recalls = select_recalls(r, 2, {}, kChairs);
    std::vector<rc::recall::Candidate> cands;
    for (const auto& rc_ : recalls)
    {
        rc::recall::Candidate c;
        c.uid = rc_.uid;
        c.mu = {static_cast<float>(rc_.kf.pose.x), static_cast<float>(rc_.kf.pose.y)};
        c.cov = Eigen::Matrix2f::Zero();
        c.cov(0, 0) = static_cast<float>(rc_.kf.pose.vx);
        c.cov(1, 1) = static_cast<float>(rc_.kf.pose.vy);
        if (rc_.exist_prob.has_value()) c.log_prior = std::log(*rc_.exist_prob);   // as recall_candidates.h reads it
        if (prior_override) c.log_prior = static_cast<float>(std::log(*prior_override));
        cands.push_back(c);
    }
    rc::recall::Params p;
    p.pi_move = 0.5f;                       // chair Tracker.RecallPiMove
    p.log_prior_new = 0.f;                  // chair Tracker.RecallLogPriorNew
    p.room_area_m2 = kRoom2AreaM2;
    const Eigen::Matrix2f R = Eigen::Matrix2f::Identity() * (kDetectionNoiseM * kDetectionNoiseM);
    auto d = rc::recall::decide(newborn, R, cands, p);
    if (best_uid and d.index) *best_uid = cands[*d.index].uid;
    return d;
}

// The logged case, over many statement histories (dip fraction 0.1 .. 0.9). Every one must give EXACTLY the decision that
// rc::recall::decide gives with the TRUE prior of that life, the fraction of its observed time the owner believed the chair
// present (the mean of the statements it actually made). "Keep the last" fails this, and so does any other summary.
static void test_real_chair_ending_on_a_dip_is_recalled()
{
    int recalled = 0, agree = 0, trials = 0;
    for (unsigned seed = 1; seed <= 50; ++seed)
    {
        std::mt19937 rng(seed);
        const double q = std::uniform_real_distribution<double>(0.1, 0.9)(rng);
        Repertory r(kGrace);
        const std::uint64_t uid = (std::uint64_t{kOwner} << 40) | 21;
        double truth = 0.0;
        live_a_life(r, uid, 2.77, 2.98, 200, q, 6, rng, 1000, &truth);
        std::uint64_t got = 0, want = 0;
        const auto d = decide_newborn(r, {2.83f, 2.94f}, &got);   // chair_24's birth, store2 p1
        const auto o = decide_newborn(r, {2.83f, 2.94f}, &want, truth);
        ++trials;
        if (d.index and got == uid) ++recalled;
        const bool same = d.index.has_value() == o.index.has_value() and got == want and
                          std::abs(d.posterior.back() - o.posterior.back()) < 1e-4f;
        if (same) ++agree;
        else if (trials - agree <= 3)
            std::println(stderr, "  seed {} q={:.2f}: memory worth {:.4f} (truth {:.4f}), P(new)={:.3f} vs {:.3f}", seed, q,
                         r.entries().at(uid).exist_prob.value_or(-1.f), truth, d.posterior.back(), o.posterior.back());
    }
    std::println("real chair, life ending on a dip: recalled {}/{}, decision as with the true prior {}/{}",
                 recalled, trials, agree, trials);
    CHECK(agree == trials);
    CHECK(recalled == trials);
}

// The term the fix keeps: a PHANTOM memory (the owner doubted it for its whole life and removed it) still needs positional
// evidence. A newborn 0.6 m away is a different object.
static void test_phantom_memory_still_needs_evidence()
{
    std::mt19937 rng(7);
    Repertory r(kGrace);
    const std::uint64_t uid = (std::uint64_t{kOwner} << 40) | 34;
    live_a_life(r, uid, 2.77, 2.98, 60, 0.95, 20, rng, 1000);   // mostly doubted, removed while doubted
    const auto d = decide_newborn(r, {3.37f, 2.98f});
    std::println("phantom memory worth {:.4f}; newborn 0.6 m away: posterior(new)={:.3f}",
                 r.entries().at(uid).exist_prob.value_or(-1.f), d.posterior.back());
    CHECK(not d.index.has_value());
}

// ACCEPTED COST (coordinator ruling, RO3 round 1): a phantom re-detected at its OWN spot (0.07 m) RESURRECTS its uid, whether
// the owner believed it briefly (~5 % of its life) or for most of it before removing it. A recurring false detection at one
// spot is the same source, so keeping its identity is right; whether it exists is then decided live by the owner.
static void test_phantom_at_its_own_spot_keeps_its_identity()
{
    for (const double q : {0.95, 0.1})   // believed ~5 % of its life; believed most of it, then removed (forced dip tail)
    {
        std::mt19937 rng(q > 0.5 ? 13 : 17);
        Repertory r(kGrace);
        const std::uint64_t uid = (std::uint64_t{kOwner} << 40) | 35;
        live_a_life(r, uid, 2.77, 2.98, 120, q, 20, rng, 1000);
        std::uint64_t got = 0;
        const auto d = decide_newborn(r, {2.83f, 2.94f}, &got);
        std::println("phantom (dip fraction {:.2f}) worth {:.4f}; newborn at its own spot: P(new)={:.3f} -> {}", q,
                     r.entries().at(uid).exist_prob.value_or(-1.f), d.posterior.back(), d.index ? "resurrects" : "new");
        CHECK(d.index.has_value() and got == uid);
    }
}

// The memory's worth survives the store/load cycle (a warm start reads it back), and an older file that holds only the
// last statement is read as ONE statement, so new ones pool with it instead of overwriting it.
static void test_worth_survives_save_and_old_files_pool()
{
    std::mt19937 rng(11);
    Repertory r(kGrace);
    const std::uint64_t uid = (std::uint64_t{kOwner} << 40) | 22;
    live_a_life(r, uid, 2.77, 2.98, 100, 0.3, 6, rng, 1000);
    const Entry& e = r.entries().at(uid);
    const auto dir = std::filesystem::temp_directory_path() / ("ro3_recall_prior_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const auto file = dir / "repertory.json";
    CHECK(save_repertory(file, r));
    Repertory back(kGrace);
    CHECK(load_repertory(file, back) == LoadResult::loaded);
    const Entry& b = back.entries().at(uid);
    CHECK(b.exist_prob.has_value() and e.exist_prob.has_value() and std::abs(*b.exist_prob - *e.exist_prob) < 1e-6f);
    CHECK(b.exist_n == e.exist_n and std::abs(b.exist_sum - e.exist_sum) < 1e-6);

    // An older file: only the last statement (exist_prob), no pool. It is one statement, and the next pools with it.
    QFile f(QString::fromStdString(file.string()));
    CHECK(f.open(QIODevice::ReadOnly));
    QJsonObject root = QJsonDocument::fromJson(f.readAll()).object();
    f.close();
    QJsonArray entries = root["entries"].toArray();
    for (qsizetype i = 0; i < entries.size(); ++i)
    {
        QJsonObject o = entries[i].toObject();
        o.remove("exist_sum"); o.remove("exist_n");
        o["exist_prob"] = static_cast<double>(kDip);
        entries[i] = o;
    }
    root["entries"] = entries;
    CHECK(f.open(QIODevice::WriteOnly | QIODevice::Truncate));
    f.write(QJsonDocument(root).toJson());
    f.close();
    Repertory r2(kGrace);
    CHECK(load_repertory(file, r2) == LoadResult::loaded);
    r2.observe(std::vector<Sighting>{chair_at(uid, 2.77, 2.98, kSeen)}, {kOwner}, {uid}, 9'000'000);
    const float pooled = r2.entries().at(uid).exist_prob.value_or(-1.f);
    std::println("old file (last statement {:.4f}) + one statement {:.4f}: worth {:.4f}", kDip, kSeen, pooled);
    CHECK(std::abs(pooled - 0.5f * (kDip + kSeen)) < 1e-5f);
    std::filesystem::remove_all(dir);
}

int main()
{
    test_real_chair_ending_on_a_dip_is_recalled();
    test_phantom_memory_still_needs_evidence();
    test_phantom_at_its_own_spot_keeps_its_identity();
    test_worth_survives_save_and_old_files_pool();
    if (failures == 0) std::println("test_recall_prior: ALL PASSED");
    return failures == 0 ? 0 : 1;
}
