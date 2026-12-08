// test_door_passage_proof.cpp — DR1 (A): ONE DOOR, TWO FACES. A door the robot went through is one passage between two rooms;
// the proof of its existence (the crossing) must come back on BOTH faces when either room is restored from memory.
//
// ★WHAT THE LIVE RUN SHOWED (toiletpilot1_D01 leg 2, 2026-12-07; ltsm_20261208_005942_512.json). The crossing proof lands on
//  ONE face only: the entry mirror (the face of the room entered) is born carrying it, while the face of the room LEFT is archived
//  by ltsm before the crossing stands, so its memory says "never crossed" (r1_door_1: L 5.70, physical 0, crossed absent; its
//  mirror r2_door_2: L 8.19, physical 2.48, crossed). SpecificWorker::confirm_carried_crossing writes the proof onto the left face's
//  CSV row and place row, never onto its node. ltsm's topology does hold the fact for the passage (passage_crossings), for both faces.
//
// ★THE MODEL. A crossing is a fact about the HOLE: P(crossed | no door) = 0 whichever face the robot entered by. So a face of a
//  passage memory says was crossed is restored crossed (the latch: no delete line) and with the crossing's physical evidence
//  ln(P(passable) / leak) (door_leaf_visibility.h crossing_logodds) — ONCE: a face whose own record already carries the crossing
//  (the entry mirror) is left exactly as it is. The evidence is dated as the face's own record is (seen_ms) and ages with it.
//  An undated record (a row written before the notes format, as the 11-01 fixture's) keeps the latch and no evidence: the restore's
//  own convention for evidence of unknown age, not something this proof may override.
//
// Bands (stated before the first run):
//   (1) face_of_crossed_passage is true for both faces of a passage with crossings >= 1, false for a face of another passage,
//       for the same face name in another room, and for a passage with 0 crossings.
//   (2) the face LEFT (not crossed in its record, L 5.70, physical 0, seen 60 s ago): restored crossed, its record's L and physical
//       each + X exactly (X = crossing_logodds(0.5, 0.05) = ln 10), and its restored P(exists) under the D01 structural prior
//       (base -0.41) >= OfferProb 0.60 (derivation: g = exp(-60/600) = 0.905, L_ev = 0.905 * 8.0 = 7.24, P = 0.999).
//   (3) the entry mirror (already crossed, L 8.19, physical 2.48): its record is unchanged, bit for bit (no double count).
//   (4) the old-format face (no L, no seen_ms): crossed latch, restored L_evidence 0 (|L| < 1e-6).
//   (5) a passage never crossed changes nothing.
//   (6) the mirror's evidence time: remembered_seen_ms = the later of the last detection and the last evidence (the crossing),
//       absent when neither happened.
// Truth is not the prior: X comes from the crossing's own model (Existence.CrossPassablePrior / CrossLeak), not from the base rate.
#include <clocale>
#include <cmath>
#include <cstdio>
#include <string>
#include <QString>
#include "../src/door_identity_table.h"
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

    const PlaceTable T(false);
    const auto restored = [&](const IdentityRow& r) { return T.restored_belief(PlaceTable::row_of(r, 0.3f, false), kNow); };
    constexpr float kBase = -0.41f;   // door_16's structural prior in D01 (door_concept.log:1953)
    const auto p_exists = [&](const PlaceBelief& b) { return 1.0f / (1.0f + std::exp(-(kBase + b.L_evidence()))); };

    // (2) the face the robot LEFT: its record never saw the crossing
    {
        IdentityRow a = face("room_2", "door_3");
        a.exist_logodds = 5.70f; a.exist_physical = 0.0f; a.seen_wall_ms = kNow - 60'000;
        const IdentityRow a2 = rc::door::with_passage_proof(a, true, X);
        CHECK(a2.crossed.value_or(false));
        CHECK(a2.exist_logodds.has_value() and std::fabs(*a2.exist_logodds - (5.70f + X)) < 1e-5f);
        CHECK(a2.exist_physical.has_value() and std::fabs(*a2.exist_physical - X) < 1e-5f);
        CHECK(a2.seen_wall_ms == a.seen_wall_ms);   // dated as the face's own record
        const PlaceBelief b = restored(a2);
        const double g = T.age_factor(PlaceTable::row_of(a2, 0.3f, false), kNow);
        std::printf("(2) face left: g %.3f  L_ev %.3f  Sp %.3f  crossed %d  P(exists) %.3f\n", g, b.L_evidence(), b.Sp(), int(b.crossed), p_exists(b));
        CHECK(b.crossed);
        CHECK(b.Sp() >= g * X - 1e-4);
        CHECK(p_exists(b) >= 0.60f);
        // without the proof the same record restores uncrossed and with no physical evidence (the live defect)
        const PlaceBelief b0 = restored(a);
        CHECK(not b0.crossed and std::fabs(b0.Sp()) < 1e-6);
    }
    // (3) the entry mirror already carries the crossing: no double count
    {
        IdentityRow m = face("room_3", "door_16");
        m.exist_logodds = 8.19f; m.exist_physical = 2.48f; m.crossed = true; m.seen_wall_ms = kNow - 60'000;
        const IdentityRow m2 = rc::door::with_passage_proof(m, true, X);
        CHECK(m2.exist_logodds == m.exist_logodds and m2.exist_physical == m.exist_physical and m2.crossed == m.crossed);
        const PlaceBelief b = restored(m2);
        std::printf("(3) entry mirror: L_ev %.3f  Sp %.3f  P(exists) %.3f\n", b.L_evidence(), b.Sp(), p_exists(b));
        CHECK(b.crossed and p_exists(b) >= 0.60f);
    }
    // (4) the old-format face (the 11-01 fixture's r3_door_16: no evidence attributes at all)
    {
        const IdentityRow o = face("room_3", "door_16");
        const IdentityRow o2 = rc::door::with_passage_proof(o, true, X);
        CHECK(o2.crossed.value_or(false));
        const PlaceBelief b = restored(o2);
        std::printf("(4) old format: L_ev %.6f  crossed %d\n", b.L_evidence(), int(b.crossed));
        CHECK(b.crossed and std::fabs(b.L_evidence()) < 1e-6f);
    }
    // (5) a passage never crossed: nothing changes
    {
        IdentityRow a = face("room_3", "door_21");
        a.exist_logodds = 1.0f; a.exist_physical = 0.0f; a.seen_wall_ms = kNow - 1000;
        const IdentityRow a2 = rc::door::with_passage_proof(a, false, X);
        CHECK(a2.exist_logodds == a.exist_logodds and a2.exist_physical == a.exist_physical and not a2.crossed.has_value());
    }
    // (6) the evidence time a face's memory carries
    {
        CHECK(not rc::door::remembered_seen_ms(0, 0).has_value());
        CHECK(rc::door::remembered_seen_ms(0, kNow) == kNow);              // the mirror: crossed, never detected from its room
        CHECK(rc::door::remembered_seen_ms(kNow - 5, kNow) == kNow);
        CHECK(rc::door::remembered_seen_ms(kNow, kNow - 5) == kNow);
    }
    std::printf(fails == 0 ? "test_door_passage_proof: ALL PASS\n" : "test_door_passage_proof: %d FAIL\n", fails);
    return fails == 0 ? 0 : 1;
}
