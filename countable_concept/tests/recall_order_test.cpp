// recall_order_test — RO1: an object born in a room BEFORE ltom's recall offers for that room have arrived must not take a fresh
// uid. A birth in a room whose recall state is UNKNOWN is not a birth in a room with NO matching memory.
//
// The agent's cycle (trk::run_cycle) is driven with the hooks of the agent minus the graph. The room's recall state is the
// cycle input `recall_known` (the agent reads it from ltom's "offers resolved" marker under the room); the offers themselves
// come from the recall() hook, as in the agent. The scene: one object at a fixed spot, seen on every cycle.
//   A. the bug     : the offers (an entry at the object's spot) arrive one cycle after the birth would have happened:
//                    the birth must wait for them and take the remembered uid, and must NOT have been born before.
//   B. new room    : ltom says "resolved, nothing offered" from the start, or after a few unknown cycles: the birth is new,
//                    at once (known) or as soon as the statement arrives (unknown). No offers ever is not a stall.
//   C. another one : an offer for a DIFFERENT object (far from the spot) arrives with the statement: the birth stays new.
//   D. default     : a cycle that carries no statement (an old tape) behaves as before: known.
// Run: ./recall_order_test
#include <cstdio>
#include <optional>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "countable_tracker_cycle.h"

using namespace rc;
namespace trk = rc::countable::trk;

static int g_fail = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static constexpr float kH = 0.62f, kW = 0.51f;

// What the agent does with the room's recall state each cycle (countable_concept/src/specificworker_lifecycle.cpp).
static void set_recall_known(trk::CycleIn& in, bool known) { in.recall_known = known; }

static trk::CoreParams core_params()
{
    trk::CoreParams p;
    p.concept_class = "nightstand";
    p.detection_noise_m = 0.20f; p.birth_frames = 6.0f; p.birth_min_sep_m = 0.6f;
    p.look_acf = rc::capture::LookAcf::from_bins({0.1, 0.2, 0.5, 1.0}, {0.5, 0.3, 0.1, 0.0}, {100, 100, 100, 100}, 0.1);
    p.birth_width_m = kW; p.birth_depth_m = kW; p.band_z0 = 0.0f; p.band_z1 = kH;
    p.admit_plausibility = 0.0f;   // the admission is not under test
    p.prior_footprint_m = kW;
    p.recall_pi_move = 0.05f;
    return p;
}

static trk::SliceIn slice_at(const Eigen::Vector2f& c)
{
    trk::SliceIn s;
    s.index = 0; s.label = "nightstand"; s.confidence = 0.9f; s.range = 2.0f + c.y(); s.support_ok = true; s.may_fit = true;
    s.frame_weight = 1.0f;
    const int g = 6;
    for (int i = 0; i < g; ++i) for (int j = 0; j < g; ++j)
    {
        s.points.emplace_back(c.x() - 0.5f * kW + kW * (i + 0.5f) / g, c.y() - 0.5f * kW, kH * (j + 0.5f) / g);
        s.points.emplace_back(c.x() - 0.5f * kW + kW * (i + 0.5f) / g, c.y() - 0.5f * kW + kW * (j + 0.5f) / g, kH);
    }
    Eigen::Vector3f m = Eigen::Vector3f::Zero();
    for (const auto& p : s.points) m += p;
    s.centroid = m / float(s.points.size());
    return s;
}

static rc::RecallCand offer(std::uint64_t uid, int n, const Eigen::Vector2f& at)
{
    rc::RecallCand r;
    r.n = n; r.cand.uid = uid; r.cand.mu = at; r.cand.cov = Eigen::Matrix2f::Identity() * 0.01f;
    return r;
}

struct Outcome { int born_cycle = -1; bool resurrected = false; std::uint64_t uid = 0; int births = 0; };

// recall_from / known_from: the cycle (1-based) at which the offers appear / the room's state becomes known (0 = from the start,
// never = no statement ever); offers: what the recall() hook returns once the state is known.
static Outcome run(int known_from, const std::vector<rc::RecallCand>& offers, int cycles = 150, bool stamp_default = false)
{
    const trk::CoreParams P = core_params();
    rc::capture::SceneTime scene;
    scene.set_hardware();
    trk::CycleState st;
    Outcome out;
    const Eigen::Vector2f spot(1.0f, 1.0f);
    std::uint64_t next_id = 100;
    std::vector<std::uint64_t> ids;
    bool known_now = false;

    struct Hooks
    {
        std::vector<std::uint64_t>& ids; std::vector<Eigen::Vector2f>& xy;
        const std::vector<rc::RecallCand>& offers; bool& known; std::uint64_t& next_id; Outcome& out; int& cycle;
        std::vector<trk::InstIn> snapshot() { return {}; }
        std::vector<std::pair<std::uint64_t, std::uint64_t>> merge(const std::vector<Eigen::Vector2f>&, float) { return {}; }
        std::vector<TrackView> tracks()
        {
            std::vector<TrackView> t;
            for (std::size_t i = 0; i < ids.size(); ++i) { TrackView v; v.id = ids[i]; v.xy = xy[i]; t.push_back(v); }
            return t;
        }
        void on_hold(bool) {}
        void on_tracked(const trk::CycleIn&, const std::vector<DetectionView>&, const TrackerResult&, const std::vector<TrackView>&) {}
        std::vector<trk::BirthReq> pmb_births(const trk::CycleIn&, const std::vector<DetectionView>&, const TrackerResult&,
                                              const std::vector<TrackView>&) { return {}; }
        std::vector<RecallCand> recall() { return known ? offers : std::vector<RecallCand>{}; }
        std::uint64_t birth(const trk::BirthDecision& d, std::size_t, const std::vector<DetectionView>&)
        {
            if (d.fate != trk::BirthFate::born) return 0;
            ++out.births;
            if (out.born_cycle < 0) { out.born_cycle = cycle; out.resurrected = d.resurrect.has_value(); out.uid = d.resurrect ? d.resurrect->uid : 0; }
            const std::uint64_t id = next_id++;
            ids.push_back(id); xy.emplace_back(d.req.c.x(), d.req.c.y());
            return id;
        }
    };
    std::vector<Eigen::Vector2f> xy;
    int cycle = 0;
    Hooks hooks{ids, xy, offers, known_now, next_id, out, cycle};

    for (int k = 1; k <= cycles; ++k)
    {
        cycle = k;
        known_now = known_from >= 0 and k >= known_from;
        trk::CycleIn in;
        in.cycle = k; in.pkt_valid = true; in.room_id = 1; in.has_polygon = true;
        in.polygon = {{-3, -3}, {3, -3}, {3, 3}, {-3, 3}};
        in.frame_id = k; in.stamp_ms = 1'000'000 + 100ull * std::uint64_t(k); in.new_observation = true;
        in.slices.push_back(slice_at(spot));
        if (not stamp_default) set_recall_known(in, known_now);
        scene.observe_wall(in.stamp_ms);
        trk::run_cycle(st, std::move(in), P, scene, hooks, true);
    }
    return out;
}

int main()
{
    const Eigen::Vector2f spot(1.0f, 1.0f);
    constexpr std::uint64_t kUid = (std::uint64_t{30} << 40) | 3;

    // The cycle at which this scene births an object when nothing holds it (the control).
    const Outcome control = run(1, {});
    CHECK(control.births == 1 and control.born_cycle > 1 and not control.resurrected);
    const int b = control.born_cycle;
    std::printf("control: born at cycle %d\n", b);

    // A. the offers (at the object's spot) arrive one cycle AFTER the birth would have happened
    {
        const Outcome o = run(b + 1, {offer(kUid, 3, spot + Eigen::Vector2f(0.05f, -0.03f))});
        std::printf("A: born_cycle=%d resurrected=%d uid=%llu births=%d\n", o.born_cycle, o.resurrected, (unsigned long long)o.uid, o.births);
        CHECK(o.births == 1);
        CHECK(o.born_cycle >= b + 1);      // not born while the state was unknown
        CHECK(o.resurrected and o.uid == kUid);
    }
    // B. a genuinely new room: ltom has said "nothing offered" from the start; or says it a few cycles late
    {
        const Outcome now = run(1, {});
        CHECK(now.births == 1 and now.born_cycle == b and not now.resurrected);
        const Outcome late = run(b + 3, {});
        CHECK(late.births == 1 and late.born_cycle >= b + 3 and not late.resurrected);
        std::printf("B: known: cycle %d; late statement: cycle %d\n", now.born_cycle, late.born_cycle);
    }
    // C. an offer for a different object does not capture the newborn
    {
        const Outcome o = run(b + 1, {offer(kUid, 3, Eigen::Vector2f(-2.4f, -2.4f))});
        CHECK(o.births == 1 and o.born_cycle >= b + 1 and not o.resurrected);
        std::printf("C: born_cycle=%d resurrected=%d\n", o.born_cycle, o.resurrected);
    }
    // D. no statement on the cycle (an old tape): the default is "known", as before the field existed
    {
        const Outcome o = run(1, {}, 150, true);
        CHECK(o.births == 1 and o.born_cycle == b);
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
