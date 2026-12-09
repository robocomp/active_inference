// test_door_passage_proof.cpp — DR1 (A): ONE DOOR, TWO FACES. A door the robot went through is one passage between two rooms;
// the proof of its existence (the crossing) must come back on BOTH faces when either room is restored from memory.
//
// ★WHAT THE LIVE RUN SHOWED (toiletpilot1_D01 leg 2, 2026-12-07; ltsm_20261208_005942_512.json). The crossing proof lands on
//  ONE face only: the entry mirror (the face of the room entered) is born carrying it, while the face of the room LEFT is archived
//  by ltsm before the crossing stands, so its memory says "never crossed" (r1_door_1: L 5.70, physical 0, crossed absent; its
//  mirror r2_door_2: L 8.19, physical 2.48, crossed). SpecificWorker::confirm_carried_crossing writes the proof onto the left face's
//  CSV row and place row, never onto its node. ltsm's topology does hold the fact for the passage (passage_crossings), for both faces.
//
// ★THE MODEL (review round 1). A crossing is a fact about the HOLE: P(crossed | no door) = 0 whichever face the robot entered by.
//  It is PROOF, and proof does not age (place_table.h: "proof, for ever"; the live crossing is never aged either). So:
//   * the MEMORY of a face stores the evidence WITHOUT a crossing's term (PlaceBelief::memory_evidence / memory_physical); the crossing
//     is the latch `crossed`, re-entered at restore as crossing_logodds = ln(P(passable)/leak), UNAGED (PlaceTable::restore_into). Only
//     the views' evidence ages. A pending crossing (the room switch not yet stood) is not proof: it is not in the memory at all.
//   * a face of a passage ltsm remembers as crossed is restored with the latch set (with_passage_proof). Its evidence is untouched:
//     the proof enters once, at restore, from the latch — the entry mirror (crossed in its own record), the face left (never crossed
//     in its record) and the mirror archived while its crossing was pending all come back with exactly one crossing term.
//   * the glue (apply_passage_proofs) REPORTS a topology that is absent (the caller defers instead of consuming the notes) and a
//     crossed passage's face in this room that no note matches.
//
// Bands (stated before the run of this round; the first round's (2) at 60 s is kept, and the same face is tested at 37 days):
//   (1) face_of_crossed_passage: true for both faces of a crossed passage, false for another room's same name, an uncrossed passage,
//       an unknown face.
//   (2) the face LEFT (record L 5.70, physical 0, not crossed): with_passage_proof sets the latch and leaves L and physical bit for
//       bit; restored at age a: L_ev = g(a)·5.70 + X and Sp = X (|err| < 1e-4), X = ln 10.
//       a = 60 s: g = exp(−0.1) = 0.905, L_ev = 7.46.  a = 37 days: g = exp(−5328) = 0, L_ev = X = 2.303, P(exists) under the D01 base
//       −0.41 = σ(1.893) = 0.869 >= 0.60.  The same record without the proof at 37 days: P = σ(−0.41) = 0.399 < 0.60.
//   (3) the entry mirror, crossing confirmed: live L_evidence = 5.70 + X; its memory = live − X (L and physical), crossed; restored at 60 s:
//       g·5.70 + X; at 37 days: X. Exactly one crossing term (the restored L_ev never exceeds the live one).
//   (4) I-4, the mirror archived while its crossing is PENDING: its memory = live − X, crossed absent; with the passage proof: restored
//       exactly as (3) (one crossing term, not two).
//   (5) the old-format face (no L, no seen_ms): latch; restored L_ev = X (|err| < 1e-4) at any age.
//   (6) a passage never crossed changes nothing; the face restores uncrossed with L_ev = g·L.
//   (7) remembered_seen_ms: the later of detection and evidence, absent when neither.
//   (8) remember() keeps its contract with a crossing term present: L_evidence() == e and Sp() == p (|err| < 1e-5).
//   (9) apply_passage_proofs: no topology ⇒ reported absent, rows unchanged; room_3 rows {door_16, door_21} ⇒ proved {door_16},
//       unmatched {}; room_3 rows {door_21} ⇒ proved {}, unmatched {door_16}; room_2 {door_3} ⇒ proved {door_3}.
// Truth is not the prior: X comes from the crossing's own model (Existence.CrossPassablePrior / CrossLeak), not from the base rate.
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <QString>
#include "../src/door_identity_table.h"
#include "../src/door_passage_proof.h"
#include "../src/door_leaf_visibility.h"
#include "../src/core/place_table.h"
#include "../../common/ltsm_topology/topology_decode.h"

using rc::door::IdentityRow;
using namespace rc::door::core;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static constexpr std::int64_t kNow = 1'796'686'668'000;   // leg 2 of toiletpilot1_D01 (ms)

static const char* kTopo = R"({"rooms":[{"name":"room_1","live":false},{"name":"room_2","live":false},{"name":"room_3","live":true}],
 "passages":[
  {"id":"passage_1","a":{"room":"room_2","face":"door_3"},"b":{"room":"room_3","face":"door_16"},"crossings":1,
   "p_pass":{"alpha":2,"beta":1},"p_open":{"alpha":1,"beta":1}},
  {"id":"passage_2","a":{"room":"room_3","face":"door_21"},"b":{"room":"room_1","face":"door_22"},"crossings":0,
   "p_pass":{"alpha":1,"beta":1},"p_open":{"alpha":1,"beta":1}}]})";

static IdentityRow face(std::string room, std::string name)
{
    IdentityRow r; r.room = std::move(room); r.name = std::move(name); r.xy = {-0.02f, 0.20f};
    r.pose = rc::door::RestorePose{-0.011f, 1.0f, 2.1f, 0.05f};
    return r;
}

int main()
{
    std::setlocale(LC_ALL, "");
    const float X = rc::door::crossing_logodds(0.5f, 0.05f);
    const auto topo = rc::topo::decode_topology(kTopo);
    CHECK(topo.has_value());
    if (not topo.has_value()) return 1;

    // (1) which faces the passage proof reaches
    CHECK(rc::topo::face_of_crossed_passage(*topo, "room_3", "door_16"));
    CHECK(rc::topo::face_of_crossed_passage(*topo, "room_2", "door_3"));
    CHECK(not rc::topo::face_of_crossed_passage(*topo, "room_1", "door_16"));   // the same name in another room is another door
    CHECK(not rc::topo::face_of_crossed_passage(*topo, "room_3", "door_21"));   // passage_2 was never crossed
    CHECK(not rc::topo::face_of_crossed_passage(*topo, "room_3", "door_99"));

    const PlaceTable T(false, kLookalikeProbDefault, false, X);
    const auto restored_at = [&](const IdentityRow& r, std::int64_t now) { return T.restored_belief(PlaceTable::row_of(r, 0.3f, false), now); };
    constexpr std::int64_t k60s = 60'000, k37d = 37LL * 86'400'000;
    constexpr float kBase = -0.41f;   // door_16's structural prior in D01 (door_concept.log:1953)
    const auto p_exists = [&](const PlaceBelief& b) { return 1.0f / (1.0f + std::exp(-(kBase + b.L_evidence()))); };
    const auto g_of = [&](std::int64_t age) { return std::exp(-T.hazard_per_s() * double(age) * 1e-3); };
    struct Inst { PlaceBelief belief; };   // what remembered_logodds / remembered_physical read

    // (2) the face the robot LEFT: its record never saw the crossing
    {
        IdentityRow a = face("room_2", "door_3");
        a.exist_logodds = 5.70f; a.exist_physical = 0.0f;
        for (const std::int64_t age : {k60s, k37d})
        {
            a.seen_wall_ms = kNow - age;
            const IdentityRow a2 = rc::door::with_passage_proof(a, true);
            CHECK(a2.crossed.value_or(false));
            CHECK(a2.exist_logodds == a.exist_logodds and a2.exist_physical == a.exist_physical and a2.seen_wall_ms == a.seen_wall_ms);
            const PlaceBelief b = restored_at(a2, kNow);
            const double g = g_of(age);
            std::printf("(2) face left, age %lld s: g %.3g  L_ev %.4f (want %.4f)  Sp %.4f  P(exists) %.3f\n", (long long)(age / 1000), g,
                        b.L_evidence(), g * 5.70 + X, b.Sp(), p_exists(b));
            CHECK(b.crossed);
            CHECK(std::fabs(b.L_evidence() - (g * 5.70 + X)) < 1e-4);
            CHECK(std::fabs(b.Sp() - X) < 1e-4);
            CHECK(p_exists(b) >= 0.60f);
            if (age == k37d)
            {
                const PlaceBelief b0 = restored_at(a, kNow);   // without the proof (the live defect)
                std::printf("    without the proof: P(exists) %.3f\n", p_exists(b0));
                CHECK(not b0.crossed and p_exists(b0) < 0.60f);
            }
        }
    }
    // (3) the entry mirror, crossing confirmed; (4) the same mirror archived while its crossing was pending
    {
        PlaceRow src; src.L_evidence = 5.70f; src.physical = 0.0f;
        for (const bool confirmed : {true, false})
        {
            Inst m{carried_belief(&src, X, {}, kLookalikeProbDefault)};
            if (confirmed) m.belief.confirm_crossing();
            const float live = m.belief.L_evidence();
            IdentityRow r = face("room_3", "door_16");
            r.exist_logodds = rc::door::remembered_logodds(m);
            r.exist_physical = rc::door::remembered_physical(m);
            if (m.belief.crossed) r.crossed = true;
            std::printf("(%d) mirror %s: live L_ev %.4f  memory %.4f / %.4f  crossed %d\n", confirmed ? 3 : 4, confirmed ? "confirmed" : "pending",
                        live, *r.exist_logodds, *r.exist_physical, int(r.crossed.value_or(false)));
            CHECK(std::fabs(live - (5.70f + X)) < 1e-4f);
            // the memory is the live belief less exactly one crossing term. (Band corrected after the first run: physical is the live Sp
            // less X, not 0 — remember(5.70, 0) keeps the 0.18 above vision's bound −ln λ = 5.52 outside the saturation, place_belief.h.)
            CHECK(std::fabs(*r.exist_logodds - (live - X)) < 1e-4f and std::fabs(*r.exist_physical - (float(m.belief.Sp()) - X)) < 1e-4f);
            CHECK(r.crossed.value_or(false) == confirmed);
            r = rc::door::with_passage_proof(r, true);   // ltsm's topology counts the passage crossed
            for (const std::int64_t age : {k60s, k37d})
            {
                r.seen_wall_ms = kNow - age;
                const PlaceBelief b = restored_at(r, kNow);
                const double g = g_of(age);
                std::printf("    age %lld s: restored L_ev %.4f (want %.4f)  P %.3f\n", (long long)(age / 1000), b.L_evidence(), g * 5.70 + X, p_exists(b));
                CHECK(b.crossed);
                CHECK(std::fabs(b.L_evidence() - (g * 5.70 + X)) < 1e-4);
                CHECK(b.L_evidence() <= live + 1e-4f);
            }
        }
    }
    // (5) the old-format face (the 11-01 fixture's r3_door_16: no evidence attributes at all)
    {
        const IdentityRow o2 = rc::door::with_passage_proof(face("room_3", "door_16"), true);
        CHECK(o2.crossed.value_or(false) and not o2.exist_logodds.has_value());
        const PlaceBelief b = restored_at(o2, kNow);
        std::printf("(5) old format: L_ev %.4f  crossed %d  P %.3f\n", b.L_evidence(), int(b.crossed), p_exists(b));
        CHECK(b.crossed and std::fabs(b.L_evidence() - X) < 1e-4f);
    }
    // (6) a passage never crossed: nothing changes
    {
        IdentityRow a = face("room_3", "door_21");
        a.exist_logodds = 1.0f; a.exist_physical = 0.0f; a.seen_wall_ms = kNow - k60s;
        const IdentityRow a2 = rc::door::with_passage_proof(a, false);
        CHECK(a2.exist_logodds == a.exist_logodds and a2.exist_physical == a.exist_physical and not a2.crossed.has_value());
        const PlaceBelief b = restored_at(a2, kNow);
        CHECK(not b.crossed and std::fabs(b.L_evidence() - g_of(k60s) * 1.0) < 1e-4);
    }
    // (7) the evidence time a face's memory carries
    {
        CHECK(not rc::door::remembered_seen_ms(0, 0).has_value());
        CHECK(rc::door::remembered_seen_ms(0, kNow) == kNow);              // the mirror: crossed, never detected from its room
        CHECK(rc::door::remembered_seen_ms(kNow - 5, kNow) == kNow);
        CHECK(rc::door::remembered_seen_ms(kNow, kNow - 5) == kNow);
    }
    // (8) remember() with a crossing term present
    {
        PlaceBelief b; b.crossing = X; b.crossed = true;
        b.remember(4.0f, 2.5f);
        std::printf("(8) remember(4.0, 2.5) with crossing %.3f: L_ev %.5f  Sp %.5f\n", X, b.L_evidence(), b.Sp());
        CHECK(std::fabs(b.L_evidence() - 4.0f) < 1e-5f and std::fabs(b.Sp() - 2.5) < 1e-5);
    }
    // (9) the glue: what the restore reports
    {
        std::vector<IdentityRow> rows{face("room_3", "door_16"), face("room_3", "door_21")};
        auto rep = rc::door::apply_passage_proofs(rows, nullptr, "room_3");
        CHECK(not rep.topology_present and rep.proved.empty() and not rows[0].crossed.has_value());
        rep = rc::door::apply_passage_proofs(rows, &*topo, "room_3");
        CHECK(rep.topology_present and rep.proved == std::vector<std::string>{"door_16"} and rep.unmatched.empty());
        CHECK(rows[0].crossed.value_or(false) and not rows[1].crossed.has_value());
        std::vector<IdentityRow> only21{face("room_3", "door_21")};
        rep = rc::door::apply_passage_proofs(only21, &*topo, "room_3");
        CHECK(rep.proved.empty() and rep.unmatched == std::vector<std::string>{"door_16"});
        std::vector<IdentityRow> r2{face("room_2", "door_3")};
        rep = rc::door::apply_passage_proofs(r2, &*topo, "room_2");
        CHECK(rep.proved == std::vector<std::string>{"door_3"} and rep.unmatched.empty());
    }
    std::printf(fails == 0 ? "test_door_passage_proof: ALL PASS\n" : "test_door_passage_proof: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
