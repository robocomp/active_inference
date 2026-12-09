// DR3 (dr2acc_01 / 04, leg 3): two door-side faults, tests written BEFORE the fix; bands stated here, before the run.
//
// (1) RESTORE vs a face of ANOTHER room. On entering remembered room_2 from room_3 the restore ran while room_3's doors were still
//     HELD (ltsm archives the room left behind a cycle later, "deleted — its room was archived by ltsm (link 4)" printed AFTER the
//     restore in 01, BEFORE it in 02 where door_2 came back). Every live door node was placed in room_2's frame through the chain
//     room_2 <- Shadow <- room_3 <- wall <- door (two localisations) and blocked any remembered face within the same-hole distance
//     (identity radius 0.85 m + width 1.01 m = 1.86 m). room_3's face of DOOR_0 (door_28) and, in 04, a spurious room_3 newborn
//     sitting on DOOR_1, held door_2's hole: "NOT restored: a live door already holds that hole", and leg 3 ran on a newborn.
//     A face belongs to ONE room (a passage has one face per room): a face of another room is never the same face as a note of this
//     one, whatever the chain says. The one exception is a FACT, not a place: the face this room was ENTERED through (the exit fact,
//     link 2) is this room's entry hole even while it is still held in the room left behind (the carry-pending case), so its note
//     must not come back as a second door.
//     Bands: door_2 is restored in every case where no door OF room_2 and not the entry face is within the same-hole distance;
//     door_3 (the entry hole) is skipped as PlaceLive whether the entry face is already carried (the mirror, of the room) or
//     still held (entry_face); a door of the room on door_2's hole still blocks it (the existing rule).
//
// (2) THE PUBLISHED APPROACH BAND (C1, aff_view_standoff_min/max). door_30 (newborn, along-wall σ 0.40 m) was offered with
//     P(complete at arrival) 0.94 at standoff 1.72 — and the band published beside it was [1.00, 0.00], "completes nowhere": it
//     was scanned at the CURRENT range σ (0.37) while the offer's prediction is made at the σ the contract is predicted to be
//     read at on arrival (the pose σ floor, 0.10). One offer, two models. The band must be the set where the offer's OWN model
//     predicts completion.
//     Bands: under the offer's problem the band is non-empty, lies inside [d_min - 4σ, d_max + 4σ], and contains the standoff the
//     offer chose (also at door_30's width σ 0.043); band non-empty <=> the chosen on-axis P(complete) > 0 at the nominal width,
//     over σ_floor in {0.05 .. 0.30}; and (the failure, for the record) the same scan at σ 0.37 is empty.
//
// FIX ROUND 1 (review task-DR3-review.md), bands stated before the run:
//   F1  a PlaceLive skip names its blocker: in the old all-doors test door_2's blocker is door_28 (room_3) at its place; door_3's is
//       the mirror door_29 (room_2); the entry hole held by fact names the entry face with by_fact and no place.
//   F3  memory's passage names the entry hole: entry_hole_note(room_3:r3_door_16 <-> room_2:r2_door_3) = door_3 (both orders, and
//       nullopt for another room or face). With that fact door_3 is skipped BY FACT and door_2 restored when the entry face's pose
//       does NOT resolve (carry pending, no mirror), and when it is MIS-placed on door_2's hole. Without the fact, an unresolved entry
//       face holds nothing: door_3 IS restored (the stated bound: one second face of the entry hole, logged by the worker).
//   F4  over p_open in {0, 0.3, 1}, σ_w in {0, 0.05, 0.15}, w in {0.75, 1.00}, σ in {0.05, 0.10, 0.20, 0.30, 0.45}: band non-empty
//       <=> the offer's chosen P(complete) > 0, and a chosen standoff with P(complete) > 0 lies inside the band (REVISED after
//       the first run, see the sweep: where a standoff of the solver's grid lies in the band).
//   F6  the scan-range assertion (true by construction) is dropped.
//
// ROUND 2 (re-review F4(c), ruling), bands stated before the run — they REPLACE round 1's F4 iff (the band was a hull over the shut and
// open components regardless of weight, so any p_open > 0 reached below d_min, into the leaf's arc, where the arrival test cannot hold):
//   * band ⊆ {door_reach_prob >= kApproachCompleteProb} over the same 90-case sweep (every mm of [lo, hi], the published formula);
//   * a standoff inside the band passes the controller's own arrival predicate (door_route.h shut_approach_done at that level);
//   * p_open in {0, .1, .3, .49} (shut dominates), σ in {.05, .1, .2}: the band is non-empty and its lower edge is >= d_min.
//
// ROUND 3 (re-review R2-1, ruling), bands stated before the run: over the same 90-case sweep the offer's chosen P(complete) > 0 <=> the
// band is non-empty, and a chosen standoff with P(complete) > 0 lies inside the band.
//
// ROUND 4 (re-review round 3, ruling: Task E's width marginalisation restored on BOTH sides), bands stated before the run: the band is
// the hull over the three width nodes of their level sets, so "band ⊆ level set" and the controller's arrival predicate are checked at
// the WIDEST node (nominal at σ_w = 0); the iff and standoff ∈ band hold over the 90 cases; with p_open < 0.5 the lower edge is >= d_min
// for σ_w in {0, .05, .15} too, and the band at σ_w > 0 contains the nominal one. test_door_look_vs_approach §2 and §3 pass (ctest).
#include <clocale>
#include <cmath>
#include <print>
#include <string>
#include <vector>
#include "../src/door_identity_table.h"
#include "../src/door_approach_pose.h"
#include "../src/door_passage_proof.h"   // F3: entry_hole_note over ltsm's topology
#include "../../controller/src/door_route.h"   // F4 round 2: the controller's own arrival predicate

using namespace rc::door;
static int fails = 0;
#define CHECK(c) do { if (not (c)) { ++fails; std::print("FAIL {}:{}  {}\n", __FILE__, __LINE__, #c); } } while (0)

static IdentityRow note(std::string name, float x, float y, float w)
{
    IdentityRow r; r.room = "room_2"; r.name = std::move(name); r.xy = {x, y};
    r.pose = RestorePose{0.0f, w, 2.14f, 0.05f};
    r.exist_logodds = 7.7f;
    return r;
}
static bool skipped_place(const RestoreDecision& d, const std::string& n)
{
    return std::ranges::any_of(d.skipped, [&](const auto& s) { return s.name == n and s.reason == SkipReason::PlaceLive; });
}
static bool restored(const RestoreDecision& d, const std::string& n)
{
    return std::ranges::any_of(d.restore, [&](const auto& r) { return r.name == n; });
}

int main()
{
    std::setlocale(LC_ALL, "");
    // ── (1) ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    const float radius = 0.2f * std::sqrt(2.0f * 9.0f);   // Tracker.DetectionNoiseM 0.2, GateMahalanobis 9 (the run's config): 0.85 m
    const std::vector<IdentityRow> notes{note("door_2", 0.11f, 0.03f, 1.01f), note("door_3", 3.04f, 1.42f, 1.01f)};
    {   // dr2acc_01: the entry mirror carried (door_29, of room_2), room_3's entry face door_16 and its DOOR_0 face door_28 HELD.
        //   door_28 nominally 2.3 m from door_2 in room_2's frame; through a fresh room frame it lands 1.66 m away (inside 1.86 m).
        const std::vector<LiveDoorFact> live{
            {"door_29", true,  false, Eigen::Vector2f(3.09f, 1.55f)},
            {"door_16", false, true,  Eigen::Vector2f(3.00f, 1.45f)},
            {"door_28", false, false, Eigen::Vector2f(0.90f, -1.40f)}};
        std::vector<LiveDoor> all;   // the old place test: every live door with a pose blocks
        for (const auto& l : live) all.push_back({l.name, l.xy_in_room, l.name == "door_29" ? "room_2" : "room_3"});
        const auto old = plan_restore(notes, "room_2", true, all, radius);
        CHECK(skipped_place(old, "door_2"));   // the fault, as it was
        for (const auto& k : old.skipped)      // F1: and it names its blocker
            if (k.name == "door_2")
                CHECK(k.by.has_value() and k.by->name == "door_28" and k.by->room == "room_3" and not k.by->by_fact
                      and k.by->xy.has_value() and std::abs(k.by->xy->x() - 0.90f) < 1e-6f and std::abs(k.by->xy->y() + 1.40f) < 1e-6f);

        const auto d = plan_restore(notes, "room_2", true, hole_holders(live), radius);
        CHECK(restored(d, "door_2"));
        CHECK(skipped_place(d, "door_3"));
        CHECK(d.restore.size() == 1);
    }
    {   // dr2acc_04: a spurious room_3 newborn held in room_3, sitting on DOOR_1, i.e. on door_2's hole in room_2's frame
        const std::vector<LiveDoorFact> live{
            {"door_30", true,  false, Eigen::Vector2f(3.09f, 1.38f)},
            {"door_29", false, false, Eigen::Vector2f(0.10f, 0.00f)},
            {"door_28", false, false, Eigen::Vector2f(0.90f, -1.40f)}};
        const auto d = plan_restore(notes, "room_2", true, hole_holders(live), radius);
        CHECK(restored(d, "door_2"));
        CHECK(skipped_place(d, "door_3"));
    }
    {   // carry pending: the crossed face still HELD in the room left behind, no mirror yet — the entry hole is still held (fact)
        const std::vector<LiveDoorFact> live{{"door_16", false, true, Eigen::Vector2f(3.05f, 1.45f)}};
        const auto d = plan_restore(notes, "room_2", true, hole_holders(live), radius);
        CHECK(skipped_place(d, "door_3"));
        CHECK(restored(d, "door_2"));
    }
    {   // a door OF room_2 on door_2's hole still holds it (the existing rule is untouched)
        const std::vector<LiveDoorFact> live{{"door_30", true, false, Eigen::Vector2f(-0.10f, 0.02f)}};
        const auto d = plan_restore(notes, "room_2", true, hole_holders(live), radius);
        CHECK(skipped_place(d, "door_2"));
        CHECK(restored(d, "door_3"));
    }
    {   // a held face with no pose blocks nothing, as before; names are carried through for the one-model adoption
        const std::vector<LiveDoorFact> live{{"door_5", false, false, std::nullopt}};
        const auto h = hole_holders(live);
        CHECK(h.size() == 1 and h[0].name == "door_5" and not h[0].xy_in_room.has_value());
    }

    // ── F1 / F3 ────────────────────────────────────────────────────────────────────────────────────────────────────────────
    {
        rc::topo::Topology t;
        rc::topo::TopoPassageInfo p; p.id = "p1"; p.room_a = "room_3"; p.face_a = "r3_door_16"; p.room_b = "room_2"; p.face_b = "r2_door_3";
        t.passages.push_back(p);
        rc::topo::TopoPassageInfo q; q.id = "p2"; q.room_a = "room_2"; q.face_a = "r2_door_2"; q.room_b = "room_1"; q.face_b = "r1_door_1";
        t.passages.push_back(q);
        CHECK(entry_hole_note(t, "room_2", "room_3", "door_16") == std::optional<std::string>("door_3"));
        CHECK(entry_hole_note(t, "room_1", "room_2", "door_2") == std::optional<std::string>("door_1"));   // the other order
        CHECK(not entry_hole_note(t, "room_2", "room_3", "door_28").has_value());   // a face memory has no passage for
        CHECK(not entry_hole_note(t, "room_1", "room_3", "door_16").has_value());   // the passage of another room
        const auto eh = EntryHole{*entry_hole_note(t, "room_2", "room_3", "door_16"), "door_16", "room_3"};
        {   // carry pending, entry face UNRESOLVED (no place), no mirror: door_3 held by fact, door_2 restored
            const std::vector<LiveDoorFact> live{{"door_16", false, true, std::nullopt, "room_3", 16}};
            const auto d = plan_restore(notes, "room_2", true, hole_holders(live, true), radius, eh);
            CHECK(skipped_place(d, "door_3") and restored(d, "door_2") and d.restore.size() == 1);
            for (const auto& k : d.skipped)
                if (k.name == "door_3") CHECK(k.by.has_value() and k.by->by_fact and k.by->name == "door_16" and not k.by->xy.has_value());
            // the same without the fact: nothing holds the entry hole, door_3 comes back (the bound the worker logs)
            const auto n = plan_restore(notes, "room_2", true, hole_holders(live, false), radius);
            CHECK(restored(n, "door_3") and restored(n, "door_2"));
        }
        {   // the entry face MIS-placed on door_2's hole by the chain: with the fact it holds no place
            const std::vector<LiveDoorFact> live{{"door_16", false, true, Eigen::Vector2f(0.15f, 0.05f), "room_3", 16}};
            const auto d = plan_restore(notes, "room_2", true, hole_holders(live, true), radius, eh);
            CHECK(restored(d, "door_2") and skipped_place(d, "door_3"));
        }
        {   // the mirror carried: door_3's blocker is the mirror (by place) or the fact; door_2 restored either way
            const std::vector<LiveDoorFact> live{{"door_29", true, false, Eigen::Vector2f(3.09f, 1.55f), "room_2", 29}};
            const auto d = plan_restore(notes, "room_2", true, hole_holders(live, false), radius);
            for (const auto& k : d.skipped)
                if (k.name == "door_3") CHECK(k.by.has_value() and k.by->name == "door_29" and k.by->room == "room_2");
            CHECK(restored(d, "door_2"));
        }
    }

    // ── (2) ────────────────────────────────────────────────────────────────────────────────────────────────────────────────
    Aperture ap;   // door_30: w 1.00, on a wall along +x, approached from +y
    ap.wall_O = {-0.60f, 0.0f}; ap.wall_u = {1.0f, 0.0f}; ap.s = 0.10f; ap.w = 1.00f;
    for (const float floor_m : {0.05f, 0.10f, 0.15f, 0.20f, 0.30f})
    {
        ApproachProblem pb;
        pb.side = 1.0f; pb.d_min = 0.30f; pb.d_max = 2.00f;
        pb.sigma = floor_m; pb.sigma_arrival = floor_m;
        pb.needed_w = 0.60f + 0.10f; pb.sigma_w = 0.0f;   // the iff at the nominal width (the band is read at it)
        pb.footprint_r = 0.5f * 0.60f + 0.10f; pb.s_floor = pb.footprint_r;
        const auto choice = choose_approach_pose(ap, pb, ApproachMemory{}, 0);
        const auto [lo, hi] = approach_band(ap, pb);
        const bool axis_choice = std::abs(choice.lateral) < 1e-4f;
        std::print("σ_floor {:.2f}: band [{:.2f},{:.2f}] chosen standoff {:.2f} lateral {:+.2f} P(complete) {:.3f}\n",
                   floor_m, lo, hi, choice.standoff, choice.lateral, choice.p_complete);
        CHECK((lo <= hi) == (axis_choice and choice.p_complete > 0.0f));
        if (floor_m == 0.10f)
        {
            CHECK(lo <= hi);
            CHECK(choice.standoff >= lo and choice.standoff <= hi);
            ApproachProblem pw = pb; pw.sigma_w = 0.043f;   // door_30's reported width σ: the offer's choice still lies in the band
            const auto cw = choose_approach_pose(ap, pw, ApproachMemory{}, 0);
            CHECK(cw.p_complete > 0.0f and cw.standoff >= lo and cw.standoff <= hi);
            ApproachProblem live = pb; live.sigma = 0.37f;   // the run's range σ: the scan C1 published
            const auto [llo, lhi] = approach_band(ap, live);
            CHECK(llo > lhi);
        }
    }
    // ── F4 round 2 (re-review ruling): the band is the set where door_reach_prob — the contract's own measurement, the mixture over the
    //    door's state the controller's arrival test reads — is >= the contract level (kApproachCompleteProb), at the offer's σ ─────────
    int cases = 0, nonempty = 0;
    for (const float po : {0.0f, 0.3f, 1.0f})
        for (const float sw : {0.0f, 0.05f, 0.15f})
            for (const float w : {0.75f, 1.00f})
                for (const float sg : {0.05f, 0.10f, 0.20f, 0.30f, 0.45f})
                {
                    Aperture a = ap; a.w = w;
                    ApproachProblem pb;
                    pb.side = 1.0f; pb.d_min = 0.30f; pb.d_max = 2.00f; pb.sigma = sg; pb.sigma_arrival = sg;
                    pb.needed_w = 0.70f; pb.sigma_w = sw; pb.p_open = po;
                    pb.footprint_r = 0.40f; pb.s_floor = pb.footprint_r;
                    const auto [lo, hi] = approach_band(a, pb);
                    ++cases; nonempty += lo <= hi;
                    // band ⊆ {door_reach_prob >= level} at the WIDEST width node (ROUND 4: the band is the hull over the width nodes' level
                    // sets, nested in w because the width only enters P(facing), so the hull is the widest node's set; at σ_w = 0 it is
                    // the nominal width, as in round 2): every millimetre of [lo, hi] on the axis, scored by the published formula
                    const float w_top = a.w + 1.7320508f * pb.sigma_w;
                    bool inside = true;
                    if (lo <= hi)
                        for (float r = lo; r <= hi + 1e-6f; r += 0.001f)
                        {
                            const float fac = prob_facing_opening(1.0f, w_top, pb.needed_w, pb.sigma);
                            inside = inside and door_reach_prob(r, pb.d_min, pb.d_max, pb.sigma, fac, pb.p_open) >= kApproachCompleteProb - 1e-4f;
                        }
                    if (not inside) std::print("  F4 p_open {:.1f} σ_w {:.2f} w {:.2f} σ {:.2f}: band [{:.3f},{:.3f}] leaves the level set\n", po, sw, w, sg, lo, hi);
                    CHECK(inside);
                    // ROUND 3 (R2-1): the offer's P(complete) is the Φ mass of the arrival range over the SAME level set: the offer and
                    // the band vanish together, and the offer's standoff is chosen inside the band
                    const auto ch = choose_approach_pose(a, pb, ApproachMemory{}, 0);
                    const bool iff3 = (ch.p_complete > 0.0f) == (lo <= hi);
                    const bool in3 = not (ch.p_complete > 0.0f) or (ch.standoff >= lo and ch.standoff <= hi);
                    if (not iff3 or not in3)
                        std::print("  R3 p_open {:.1f} σ_w {:.2f} w {:.2f} σ {:.2f}: band [{:.3f},{:.3f}] chosen {:.3f} P {:.4f}\n",
                                   po, sw, w, sg, lo, hi, ch.standoff, ch.p_complete);
                    CHECK(iff3);
                    CHECK(in3);
                    // a standoff inside the band passes the CONTROLLER's arrival predicate (door_route.h shut_approach_done at the level)
                    if (lo <= hi)
                    {
                        const float mid = 0.5f * (lo + hi);
                        const float fac = prob_facing_opening(1.0f, w_top, pb.needed_w, pb.sigma);   // at the widest node (σ_w = 0: nominal)
                        const bool in_reach = door_reach_prob(mid, pb.d_min, pb.d_max, pb.sigma, fac, pb.p_open) >= kApproachCompleteProb;
                        CHECK(rc::door_route::shut_approach_done(false, std::optional<bool>(in_reach)));
                    }
                }
    std::print("F4: {} cases, {} with a non-empty band\n", cases, nonempty);
    for (const float po : {0.0f, 0.1f, 0.3f, 0.49f})   // the shut component dominates: the band never reaches into the leaf's arc
        for (const float sg : {0.05f, 0.10f, 0.20f})
            for (const float sw : {0.0f, 0.05f, 0.15f})   // ROUND 4: the width nodes change only P(facing), never the arc
            {
                ApproachProblem pb;
                pb.side = 1.0f; pb.d_min = 0.30f; pb.d_max = 2.00f; pb.sigma = sg; pb.sigma_arrival = sg;
                pb.needed_w = 0.70f; pb.p_open = po; pb.sigma_w = sw; pb.footprint_r = 0.40f; pb.s_floor = pb.footprint_r;
                const auto [lo, hi] = approach_band(ap, pb);
                if (lo <= hi) CHECK(lo >= pb.d_min);
                CHECK(lo <= hi);   // a shut-dominated door 1.00 m wide at these σ has a band (the old cases did)
                ApproachProblem nom = pb; nom.sigma_w = 0.0f;   // the width nodes only widen the band (nested sets)
                const auto [nlo, nhi] = approach_band(ap, nom);
                if (nlo <= nhi) CHECK(lo <= nlo + 1e-5f and hi >= nhi - 1e-5f);
            }
    if (fails) std::print("test_door_dr3: {} FAILURE(S)\n", fails); else std::print("test_door_dr3: ALL PASS\n");
    return fails != 0;
}
