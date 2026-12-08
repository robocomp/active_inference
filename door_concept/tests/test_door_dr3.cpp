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
#include <clocale>
#include <cmath>
#include <print>
#include <string>
#include <vector>
#include "../src/door_identity_table.h"
#include "../src/door_approach_pose.h"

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
        for (const auto& l : live) all.push_back({l.name, l.xy_in_room});
        CHECK(skipped_place(plan_restore(notes, "room_2", true, all, radius), "door_2"));   // the fault, as it was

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
            CHECK(lo >= pb.d_min - 4.0f * pb.sigma and hi <= pb.d_max + 4.0f * pb.sigma);
            CHECK(choice.standoff >= lo and choice.standoff <= hi);
            ApproachProblem pw = pb; pw.sigma_w = 0.043f;   // door_30's reported width σ: the offer's choice still lies in the band
            const auto cw = choose_approach_pose(ap, pw, ApproachMemory{}, 0);
            CHECK(cw.p_complete > 0.0f and cw.standoff >= lo and cw.standoff <= hi);
            ApproachProblem live = pb; live.sigma = 0.37f;   // the run's range σ: the scan C1 published
            const auto [llo, lhi] = approach_band(ap, live);
            CHECK(llo > lhi);
        }
    }
    if (fails) std::print("test_door_dr3: {} FAILURE(S)\n", fails); else std::print("test_door_dr3: ALL PASS\n");
    return fails != 0;
}
